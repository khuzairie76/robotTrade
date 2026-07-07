//+------------------------------------------------------------------+
//|                                       DeepSeekTraderXAU.mq5      |
//|                              XAU VERSION - June 2026             |
//|  Notes:                                                          |
//|   1. Uses full HTTP response length in CharArrayToString         |
//|   2. Sends OHLC data oldest-first to Python server               |
//|   3. Includes timer/status logging                               |
//+------------------------------------------------------------------+
#property copyright "Nur Khuzairie Zakwan"
#property link      "https://your-website.com"
#property version   "1.00"

#include <Trade\Trade.mqh>
#include <Trade\PositionInfo.mqh>
#include <Trade\OrderInfo.mqh>

input string   ServerURL        = "http://127.0.0.1:5004";  // DeepSeek Server URL
input string   TradeSymbol      = "";                       // Leave empty to use chart symbol
input ENUM_TIMEFRAMES TradeTimeframe = PERIOD_H1;            // Trading Timeframe
input double   RiskPercent      = 0.3;                       // Risk per trade (%)
input int      MaxDailyTrades   = 20;                       // Max daily trades
input int      MagicNumber      = 2024002;                   // EA Magic Number
input int      MaxBars          = 100;                       // Bars for analysis
input int      ServerTimeout    = 25000;                     // Server timeout (ms)
input int      CheckInterval    = 300;                       // Seconds between checks
input double   DailyProfitCap   = 2000;                       // Stop new entries when daily realized PnL >= cap (account currency, 0=off)
input double   DailyLossCap     = 1500;                       // Stop new entries when daily realized PnL <= -cap (account currency, 0=off)
input ENUM_TIMEFRAMES DadTimeframe     = PERIOD_D1;          // Higher timeframe (Dad)
input ENUM_TIMEFRAMES MotherTimeframe  = PERIOD_H4;          // Bias timeframe (Mother)
input ENUM_TIMEFRAMES BabyTimeframe    = PERIOD_H1;          // Setup timeframe (Baby)
input ENUM_TIMEFRAMES TriggerTimeframe = PERIOD_M15;         // Entry timeframe (Trigger)
input double   MaxXauStopPips   = 60.0;                      // Hard max stop distance for XAU (pips)
input double   MaxXauTakeProfitPips = 120.0;                 // Hard max TP distance for XAU (pips)
input double   MaxXauEntryGapPips = 35.0;                    // Max pending entry gap from market for XAU (pips)
input int      PendingOrderMaxMinutes = 45;                  // Auto-cancel untouched pending orders after N minutes
input int      StartupEntryDelaySec = 90;                    // Delay new entries after EA attach/restart

CTrade trade;
CPositionInfo positionInfo;
COrderInfo orderInfo;

datetime lastCheck     = 0;
int      dailyTrades   = 0;
double   currentEquity = 0;
datetime g_startedAt   = 0;

char   g_resultData[];
string g_responseHeaders;
string g_tradeSymbol = "";

string g_lastAction = "";
string g_lastPattern = "";
string g_lastPatternConfirmed = "";
string g_lastPatternReason = "";
string g_lastPatternWeight = "";
string g_lastTradeStyle = "";
string g_lastStructure = "";
string g_lastChoch = "";
double g_lastSignalVolume = 0.0;
double g_lastSignalStopLoss = 0.0;
double g_lastSignalTakeProfit = 0.0;
double g_lastSignalConfidence = 0.0;
double g_lastEntryPrice = 0.0;
datetime g_lastEntryTime = 0;
long g_lastPositionId = 0;
ulong g_lastReportedCloseDeal = 0;
double g_dailyRealizedPnl = 0.0;
int g_dailyDayKey = -1;

int CurrentDayKey()
{
    MqlDateTime dt;
    TimeCurrent(dt);
    return dt.year * 10000 + dt.mon * 100 + dt.day;
}

void EnsureDailyState()
{
    int dayKey = CurrentDayKey();
    if(g_dailyDayKey == -1)
    {
        g_dailyDayKey = dayKey;
        return;
    }

    if(dayKey != g_dailyDayKey)
    {
        g_dailyDayKey = dayKey;
        dailyTrades = 0;
        g_dailyRealizedPnl = 0.0;
        Print("New day - counters reset (daily trades and daily realized PnL)");
    }
}

bool IsDailyPnLCapReached(string &reason)
{
    reason = "";

    if(DailyProfitCap > 0.0 && g_dailyRealizedPnl >= DailyProfitCap)
    {
        reason = StringFormat("Daily profit cap reached: %.2f >= %.2f", g_dailyRealizedPnl, DailyProfitCap);
        return true;
    }

    if(DailyLossCap > 0.0 && g_dailyRealizedPnl <= -MathAbs(DailyLossCap))
    {
        reason = StringFormat("Daily loss cap reached: %.2f <= %.2f", g_dailyRealizedPnl, -MathAbs(DailyLossCap));
        return true;
    }

    return false;
}

string JsonEscape(string value)
{
    string escaped = value;
    StringReplace(escaped, "\\", "\\\\");
    StringReplace(escaped, "\"", "\\\"");
    StringReplace(escaped, "\r", "\\r");
    StringReplace(escaped, "\n", "\\n");
    StringReplace(escaped, "\t", "\\t");
    return escaped;
}

long PositionIdFromDeal(ulong dealTicket)
{
    if(dealTicket == 0)
        return 0;
    if(!HistoryDealSelect(dealTicket))
        return 0;
    return (long)HistoryDealGetInteger(dealTicket, DEAL_POSITION_ID);
}

//+------------------------------------------------------------------+
string ResolveTradeSymbol()
{
    string chartSymbol = _Symbol;
    string requested   = TradeSymbol;

    // Default to chart symbol when input is empty.
    if(requested == "")
        return chartSymbol;

    // If requested symbol exists in Market Watch, use it.
    if(SymbolSelect(requested, true))
        return requested;

    // Common broker case: chart has prefix/suffix (e.g. #XAUUSD, XAUUSD.a).
    if(StringFind(chartSymbol, requested) >= 0 || StringFind(requested, chartSymbol) >= 0)
        return chartSymbol;

    // Safe fallback.
    return chartSymbol;
}

//+------------------------------------------------------------------+
int OnInit()
{
    g_tradeSymbol = ResolveTradeSymbol();
    SymbolSelect(g_tradeSymbol, true);
    g_startedAt = TimeCurrent();

    EventSetTimer(60);
    trade.SetExpertMagicNumber(MagicNumber);

    Print("=== DeepSeek Trader EA XAU v1.00 ===");
    Print("Chart Symbol: ", _Symbol);
    Print("Trade Symbol: ", g_tradeSymbol);
    Print("Timeframe: ", EnumToString(TradeTimeframe));
    Print("Risk/trade: ", DoubleToString(RiskPercent, 1), "%");
        Print("Daily PnL caps: profit=", DoubleToString(DailyProfitCap, 2),
            " loss=", DoubleToString(DailyLossCap, 2),
            " (0 means disabled)");
    Print("Server: ", ServerURL);
    Print("Check every: ", CheckInterval, " seconds");
        Print("MTF hierarchy: Dad=", EnumToString(DadTimeframe),
            " Mother=", EnumToString(MotherTimeframe),
            " Baby=", EnumToString(BabyTimeframe),
            " Trigger=", EnumToString(TriggerTimeframe));

    CheckServerHealth();

    return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
    EventKillTimer();
    Print("DeepSeek Trader XAU EA removed. Reason: ", reason);
}

//+------------------------------------------------------------------+
void OnTick()
{
    RunAnalysisCycle("tick");
}

void RunAnalysisCycle(string source)
{
    if(!IsTradingAllowed())
    {
        static datetime lastBlockedLog = 0;
        if(TimeCurrent() - lastBlockedLog >= 60)
        {
            Print("Analysis skipped (", source, "): trading not allowed | terminal=",
                  (int)TerminalInfoInteger(TERMINAL_TRADE_ALLOWED),
                  " mql=", (int)MQLInfoInteger(MQL_TRADE_ALLOWED),
                  " account=", (int)AccountInfoInteger(ACCOUNT_TRADE_ALLOWED),
                  " expert=", (int)AccountInfoInteger(ACCOUNT_TRADE_EXPERT));
            lastBlockedLog = TimeCurrent();
        }
        return;
    }

    EnsureDailyState();

    // Clean up stale pending entries so the EA can request fresh setups.
    DeleteStalePendingOrders();
    EnforceSingleEntryPolicy();

    if(StartupEntryDelaySec > 0)
    {
        int sinceStart = (int)(TimeCurrent() - g_startedAt);
        if(sinceStart >= 0 && sinceStart < StartupEntryDelaySec)
        {
            static datetime lastStartupDelayLog = 0;
            if(TimeCurrent() - lastStartupDelayLog >= 30)
            {
                Print("Startup entry delay active: ", sinceStart, "/", StartupEntryDelaySec,
                      " sec. Waiting before allowing new entries.");
                lastStartupDelayLog = TimeCurrent();
            }
            return;
        }
    }

    string pnlCapReason = "";
    if(IsDailyPnLCapReached(pnlCapReason))
    {
        Print("Daily PnL cap active - skipping new entries. ", pnlCapReason);
        return;
    }

    if(dailyTrades >= MaxDailyTrades)
        return;

    if(TimeCurrent() - lastCheck < CheckInterval)
        return;

    lastCheck = TimeCurrent();

    string jsonData = PrepareMarketData();
    if(jsonData != "")
        SendToServer(jsonData);
}

//+------------------------------------------------------------------+
bool IsTradingAllowed()
{
    return (TerminalInfoInteger(TERMINAL_TRADE_ALLOWED) &&
            MQLInfoInteger(MQL_TRADE_ALLOWED)           &&
            AccountInfoInteger(ACCOUNT_TRADE_ALLOWED)   &&
            AccountInfoInteger(ACCOUNT_TRADE_EXPERT));
}

//+------------------------------------------------------------------+
bool HasOpenPosition()
{
    for(int i = PositionsTotal() - 1; i >= 0; i--)
    {
        if(positionInfo.SelectByIndex(i))
        {
            if(positionInfo.Symbol() == g_tradeSymbol &&
               positionInfo.Magic() == MagicNumber)
                return true;
        }
    }
    return false;
}

int CountOpenPositions()
{
    int count = 0;
    for(int i = PositionsTotal() - 1; i >= 0; i--)
    {
        if(positionInfo.SelectByIndex(i))
        {
            if(positionInfo.Symbol() == g_tradeSymbol &&
               positionInfo.Magic() == MagicNumber)
                count++;
        }
    }
    return count;
}

bool HasPendingOrder()
{
    for(int i = OrdersTotal() - 1; i >= 0; i--)
    {
        if(orderInfo.SelectByIndex(i))
        {
            if(orderInfo.Symbol() == g_tradeSymbol &&
               orderInfo.Magic() == MagicNumber)
                return true;
        }
    }
    return false;
}

int CountPendingOrders()
{
    int count = 0;
    for(int i = OrdersTotal() - 1; i >= 0; i--)
    {
        if(orderInfo.SelectByIndex(i))
        {
            if(orderInfo.Symbol() == g_tradeSymbol &&
               orderInfo.Magic() == MagicNumber)
                count++;
        }
    }
    return count;
}

void EnforceSingleEntryPolicy()
{
    int openCount = CountOpenPositions();
    int pendingCount = CountPendingOrders();

    // If a live position exists, remove all pending entries to avoid stacking.
    if(openCount >= 1 && pendingCount > 0)
    {
        Print("Single-entry policy: open position exists; deleting all pending orders.");
        DeletePendingOrders();
        pendingCount = CountPendingOrders();
    }

    // If no position exists but multiple pending entries were created, keep only one.
    if(openCount == 0 && pendingCount > 1)
    {
        ulong keepTicket = 0;
        datetime oldestTime = 0;

        for(int i = OrdersTotal() - 1; i >= 0; i--)
        {
            if(orderInfo.SelectByIndex(i))
            {
                if(orderInfo.Symbol() == g_tradeSymbol &&
                   orderInfo.Magic() == MagicNumber)
                {
                    datetime setupTime = orderInfo.TimeSetup();
                    if(keepTicket == 0 || setupTime < oldestTime)
                    {
                        keepTicket = orderInfo.Ticket();
                        oldestTime = setupTime;
                    }
                }
            }
        }

        for(int i = OrdersTotal() - 1; i >= 0; i--)
        {
            if(orderInfo.SelectByIndex(i))
            {
                if(orderInfo.Symbol() == g_tradeSymbol &&
                   orderInfo.Magic() == MagicNumber)
                {
                    ulong ticket = orderInfo.Ticket();
                    if(ticket != keepTicket)
                    {
                        if(trade.OrderDelete(ticket))
                            Print("Single-entry policy: deleted duplicate pending order ticket: ", ticket);
                        else
                            Print("Single-entry policy: failed to delete duplicate pending order ticket: ", ticket,
                                  " | RetCode: ", trade.ResultRetcode(),
                                  " | ", trade.ResultRetcodeDescription());
                    }
                }
            }
        }

        Print("Single-entry policy: kept pending order ticket: ", keepTicket);
    }
}

bool DeletePendingOrders()
{
    bool deleted = false;
    for(int i = OrdersTotal() - 1; i >= 0; i--)
    {
        if(orderInfo.SelectByIndex(i))
        {
            if(orderInfo.Symbol() == g_tradeSymbol &&
               orderInfo.Magic() == MagicNumber)
            {
                ulong ticket = orderInfo.Ticket();
                if(trade.OrderDelete(ticket))
                {
                    Print("Deleted pending order ticket: ", ticket);
                    deleted = true;
                }
                else
                {
                    Print("Failed to delete pending order ticket: ", ticket,
                          " | RetCode: ", trade.ResultRetcode(),
                          " | ", trade.ResultRetcodeDescription());
                }
            }
        }
    }
    return deleted;
}

bool DeleteStalePendingOrders()
{
    if(PendingOrderMaxMinutes <= 0)
        return false;

    bool deleted = false;
    datetime now = TimeCurrent();
    int maxAgeSec = PendingOrderMaxMinutes * 60;

    for(int i = OrdersTotal() - 1; i >= 0; i--)
    {
        if(orderInfo.SelectByIndex(i))
        {
            if(orderInfo.Symbol() == g_tradeSymbol &&
               orderInfo.Magic() == MagicNumber)
            {
                datetime setupTime = orderInfo.TimeSetup();
                int ageSec = (int)(now - setupTime);
                if(ageSec >= maxAgeSec)
                {
                    ulong ticket = orderInfo.Ticket();
                    if(trade.OrderDelete(ticket))
                    {
                        Print("Deleted stale pending order ticket: ", ticket,
                              " | Age: ", ageSec, " sec");
                        deleted = true;
                    }
                    else
                    {
                        Print("Failed to delete stale pending order ticket: ", ticket,
                              " | Age: ", ageSec, " sec",
                              " | RetCode: ", trade.ResultRetcode(),
                              " | ", trade.ResultRetcodeDescription());
                    }
                }
            }
        }
    }

    return deleted;
}

bool CloseOpenPosition()
{
    Print("CloseOpenPosition() called, but early exits are disabled in this EA.");
    return false;
}

bool BuildTimeframePayload(ENUM_TIMEFRAMES tf, int bars,
                           string &tfName, string &pricesOut, string &volumesOut)
{
    MqlRates rates[];
    ArraySetAsSeries(rates, false);

    int copied = CopyRates(g_tradeSymbol, tf, 0, bars, rates);
    if(copied < bars)
    {
        Print("MTF copy failed for ", EnumToString(tf),
              " bars: ", copied, " error: ", GetLastError());
        return false;
    }

    tfName = EnumToString(tf);
    pricesOut = "[";
    for(int i = 0; i < bars; i++)
    {
        pricesOut += StringFormat(
            "[%.5f,%.5f,%.5f,%.5f]%s",
            rates[i].open,
            rates[i].high,
            rates[i].low,
            rates[i].close,
            (i < bars - 1 ? "," : "")
        );
    }
    pricesOut += "]";

    volumesOut = "[";
    for(int i = 0; i < bars; i++)
    {
        volumesOut += StringFormat(
            "%I64d%s",
            rates[i].tick_volume,
            (i < bars - 1 ? "," : "")
        );
    }
    volumesOut += "]";

    return true;
}

//+------------------------------------------------------------------+
string PrepareMarketData()
{
    MqlRates rates[];

    // Chronological order: oldest -> newest
    ArraySetAsSeries(rates, false);

    int copied = CopyRates(g_tradeSymbol, TradeTimeframe, 0, MaxBars, rates);

    if(copied < MaxBars)
    {
        Print("Failed to copy rates. Bars copied: ", copied,
              " Error: ", GetLastError());
        return "";
    }

    Print("=== SENDING TO SERVER ===");
    Print("Bars copied: ", copied);
    Print("Bar 0 (oldest) time: ", TimeToString(rates[0].time));
    Print("Bar 0 (oldest) close: ", rates[0].close);
    Print("Bar ", MaxBars - 1, " (newest) time: ",
          TimeToString(rates[MaxBars - 1].time));
    Print("Bar ", MaxBars - 1, " (newest) close: ", rates[MaxBars - 1].close);
    Print("Current Bid: ", SymbolInfoDouble(g_tradeSymbol, SYMBOL_BID));
    Print("Current Ask: ", SymbolInfoDouble(g_tradeSymbol, SYMBOL_ASK));

    string prices = "[";
    for(int i = 0; i < MaxBars; i++)
    {
        prices += StringFormat(
            "[%.5f,%.5f,%.5f,%.5f]%s",
            rates[i].open,
            rates[i].high,
            rates[i].low,
            rates[i].close,
            (i < MaxBars - 1 ? "," : "")
        );
    }
    prices += "]";

    string volumes = "[";
    for(int i = 0; i < MaxBars; i++)
    {
        volumes += StringFormat(
            "%I64d%s",
            rates[i].tick_volume,
            (i < MaxBars - 1 ? "," : "")
        );
    }
    volumes += "]";

    string dadTf = "", motherTf = "", babyTf = "", triggerTf = "";
    string dadPrices = "[]", motherPrices = "[]", babyPrices = "[]", triggerPrices = "[]";
    string dadVolumes = "[]", motherVolumes = "[]", babyVolumes = "[]", triggerVolumes = "[]";

    bool dadOk = BuildTimeframePayload(DadTimeframe, MaxBars, dadTf, dadPrices, dadVolumes);
    bool motherOk = BuildTimeframePayload(MotherTimeframe, MaxBars, motherTf, motherPrices, motherVolumes);
    bool babyOk = BuildTimeframePayload(BabyTimeframe, MaxBars, babyTf, babyPrices, babyVolumes);
    bool triggerOk = BuildTimeframePayload(TriggerTimeframe, MaxBars, triggerTf, triggerPrices, triggerVolumes);

    if(!dadOk) dadTf = EnumToString(DadTimeframe);
    if(!motherOk) motherTf = EnumToString(MotherTimeframe);
    if(!babyOk) babyTf = EnumToString(BabyTimeframe);
    if(!triggerOk) triggerTf = EnumToString(TriggerTimeframe);

    string mtf = StringFormat(
        "\"mtf\":{"
        "\"dad\":{\"timeframe\":\"%s\",\"prices\":%s,\"volumes\":%s},"
        "\"mother\":{\"timeframe\":\"%s\",\"prices\":%s,\"volumes\":%s},"
        "\"baby\":{\"timeframe\":\"%s\",\"prices\":%s,\"volumes\":%s},"
        "\"trigger\":{\"timeframe\":\"%s\",\"prices\":%s,\"volumes\":%s}"
        "}",
        dadTf, dadPrices, dadVolumes,
        motherTf, motherPrices, motherVolumes,
        babyTf, babyPrices, babyVolumes,
        triggerTf, triggerPrices, triggerVolumes
    );

    currentEquity = AccountInfoDouble(ACCOUNT_EQUITY);

    string json = StringFormat(
        "{\"symbol\":\"%s\"," 
        "\"timeframe\":\"%s\"," 
        "\"equity\":%.2f," 
        "\"bid\":%.5f," 
        "\"ask\":%.5f," 
        "\"prices\":%s," 
        "\"volumes\":%s,%s}",
        g_tradeSymbol,
        EnumToString(TradeTimeframe),
        currentEquity,
        SymbolInfoDouble(g_tradeSymbol, SYMBOL_BID),
        SymbolInfoDouble(g_tradeSymbol, SYMBOL_ASK),
        prices,
        volumes,
        mtf
    );

    Print("JSON Length: ", StringLen(json));
    return json;
}

//+------------------------------------------------------------------+
void SendToServer(string jsonData)
{
    string url     = ServerURL + "/api/analyze";
    string headers = "Content-Type: application/json\r\n";

    char postData[];
    StringToCharArray(jsonData, postData, 0, StringLen(jsonData));

    ResetLastError();
    int httpCode = WebRequest(
        "POST",
        url,
        headers,
        ServerTimeout,
        postData,
        g_resultData,
        g_responseHeaders
    );

    if(httpCode == -1)
    {
        int err = GetLastError();
        Print("WebRequest failed. Error: ", err);
        if(err == 4014)
            Print(">>> FIX: Add '", ServerURL, "' to Tools > Options > Expert Advisors > Allow WebRequest URLs");
        return;
    }

    if(httpCode != 200)
    {
        string errBody = CharArrayToString(g_resultData, 0, ArraySize(g_resultData));
        Print("Server returned HTTP ", httpCode,
              " | BodyLen: ", StringLen(errBody),
              " | Body: ", errBody,
              " | RespHeaders: ", g_responseHeaders);
        return;
    }

    string responseStr = CharArrayToString(g_resultData, 0, ArraySize(g_resultData));
    Print("Server response (", StringLen(responseStr), " chars): ", responseStr);

    ProcessServerResponse(responseStr);
}

//+------------------------------------------------------------------+
void CheckServerHealth()
{
    string url     = ServerURL + "/api/health";
    string headers = "Content-Type: application/json\r\n";
    char   emptyPost[];
    char   resultData[];
    string respHeaders;

    int httpCode = WebRequest("GET", url, headers, ServerTimeout,
                              emptyPost, resultData, respHeaders);

    if(httpCode == -1)
    {
        Print("Health check failed - server may not be running");
        Print("Start the Python server: python deepseek_env/DeepSeekServer.py");
        return;
    }

    if(httpCode != 200)
    {
        string errResp = CharArrayToString(resultData, 0, ArraySize(resultData));
        Print("Server health HTTP ", httpCode,
              " | BodyLen: ", StringLen(errResp),
              " | Body: ", errResp);
        return;
    }

    string resp = CharArrayToString(resultData, 0, ArraySize(resultData));
    if(StringLen(resp) == 0)
    {
        Print("Server health: <empty body> HTTP 200");
        return;
    }

    Print("Server health: ", resp);
}

//+------------------------------------------------------------------+
string GetJSONValue(string json, string key)
{
    string searchKey = "\"" + key + "\":";
    int startPos = StringFind(json, searchKey);
    if(startPos == -1) return "";

    startPos += StringLen(searchKey);

    while(startPos < StringLen(json) &&
          (StringGetCharacter(json, startPos) == ' ' ||
           StringGetCharacter(json, startPos) == '\t'))
        startPos++;

    if(StringGetCharacter(json, startPos) == '"')
    {
        startPos++;
        int endPos = StringFind(json, "\"", startPos);
        if(endPos == -1) return "";
        return StringSubstr(json, startPos, endPos - startPos);
    }
    else
    {
        int endPos = startPos;
        while(endPos < StringLen(json) &&
              StringGetCharacter(json, endPos) != ',' &&
              StringGetCharacter(json, endPos) != '}' &&
              StringGetCharacter(json, endPos) != ']')
            endPos++;
        return StringSubstr(json, startPos, endPos - startPos);
    }
}

string GetJSONObject(string json, string key)
{
    string searchKey = "\"" + key + "\":";
    int startPos = StringFind(json, searchKey);
    if(startPos == -1) return "";

    startPos += StringLen(searchKey);
    while(startPos < StringLen(json) &&
          (StringGetCharacter(json, startPos) == ' ' ||
           StringGetCharacter(json, startPos) == '\t'))
        startPos++;

    if(StringGetCharacter(json, startPos) == '{')
    {
        int braceCount = 0;
        int endPos     = startPos;
        do
        {
            ushort ch = StringGetCharacter(json, endPos);
            if(ch == '{') braceCount++;
            if(ch == '}') braceCount--;
            endPos++;
        }
        while(braceCount > 0 && endPos < StringLen(json));

        return StringSubstr(json, startPos, endPos - startPos);
    }
    return "";
}

//+------------------------------------------------------------------+
void ProcessServerResponse(string response)
{
    if(StringFind(response, "\"error\"") != -1)
    {
        Print("Server error: ", GetJSONValue(response, "error"));
        return;
    }

    string tradeOrderStr = GetJSONObject(response, "trade_order");
    if(tradeOrderStr == "")
    {
        Print("No trade_order in response: ", response);
        return;
    }

    string action = GetJSONValue(tradeOrderStr, "action");

    if(action == "HOLD" || action == "")
    {
        string reason = GetJSONValue(tradeOrderStr, "reason");
        if(reason == "") reason = GetJSONValue(tradeOrderStr, "reasoning");
        Print("No trade: ", reason);
        return;
    }

    string suggested_sl = GetJSONValue(tradeOrderStr, "suggested_stop_loss_pips");
    string suggested_tp = GetJSONValue(tradeOrderStr, "suggested_take_profit_pips");
    string entry_mode = GetJSONValue(tradeOrderStr, "entry_mode");
    string entry_status = GetJSONValue(tradeOrderStr, "entry_status");
    string entry_reason = GetJSONValue(tradeOrderStr, "entry_reason");
    double entryPrice = StringToDouble(GetJSONValue(tradeOrderStr, "entry_price"));
    string pattern = GetJSONValue(tradeOrderStr, "pattern");
    string pattern_confirmed = GetJSONValue(tradeOrderStr, "pattern_confirmed");
    string pattern_reason = GetJSONValue(tradeOrderStr, "pattern_reason");
    string pattern_weight = GetJSONValue(tradeOrderStr, "pattern_weight");

    if(suggested_sl != "")
        Print("Suggested SL pips: ", suggested_sl);
    if(suggested_tp != "")
        Print("Suggested TP pips: ", suggested_tp);
    if(pattern != "")
        Print("Pattern: ", pattern, " | Confirmed: ", pattern_confirmed,
              " | Reason: ", pattern_reason, " | Weight: ", pattern_weight);
    if(entry_mode != "")
        Print("Entry Mode: ", entry_mode, " | Status: ", entry_status,
              " | Entry Price: ", DoubleToString(entryPrice, 5), " | Reason: ", entry_reason);

    if(entry_mode == "" || entry_status == "" || entry_reason == "")
    {
        Print("Rejected signal: missing entry metadata (mode/status/reason). No trade executed.");
        return;
    }

    if(entry_status == "PLACE_LIMIT" && entry_mode != "LIMIT")
    {
        Print("Rejected signal: PLACE_LIMIT without LIMIT mode. No trade executed.");
        return;
    }

    if(entry_status == "ENTER_NOW" && entry_mode != "MARKET")
    {
        Print("Rejected signal: ENTER_NOW without MARKET mode. No trade executed.");
        return;
    }

    if(entry_status == "HOLD" || action == "HOLD")
    {
        if(HasPendingOrder())
        {
            Print("Signal no longer valid; deleting stale pending orders.");
            DeletePendingOrders();
        }
        return;
    }

    if(HasOpenPosition())
    {
        Print("Open position exists; ignoring new entry signal.");
        return;
    }

    if(entry_status == "CANCEL_PENDING")
    {
        if(HasPendingOrder())
        {
            Print("AI invalidation/fakeout detected; canceling pending orders.");
            DeletePendingOrders();
        }
        return;
    }

    ExecuteTrade(tradeOrderStr);
}

//+------------------------------------------------------------------+
void ExecuteTrade(string tradeOrderStr)
{
    string action      = GetJSONValue(tradeOrderStr, "action");
    double volume      = StringToDouble(GetJSONValue(tradeOrderStr, "volume"));
    double stopLoss    = StringToDouble(GetJSONValue(tradeOrderStr, "stop_loss"));
    double takeProfit  = StringToDouble(GetJSONValue(tradeOrderStr, "take_profit"));
    double confidence  = StringToDouble(GetJSONValue(tradeOrderStr, "confidence"));
    string entry_mode  = GetJSONValue(tradeOrderStr, "entry_mode");
    string entry_status = GetJSONValue(tradeOrderStr, "entry_status");
    double entryPrice  = StringToDouble(GetJSONValue(tradeOrderStr, "entry_price"));
    string execution_profile = GetJSONValue(tradeOrderStr, "execution_profile");
    string reasoning   = GetJSONValue(tradeOrderStr, "reasoning");
    string pattern     = GetJSONValue(tradeOrderStr, "pattern");
    string pattern_confirmed = GetJSONValue(tradeOrderStr, "pattern_confirmed");
    string pattern_reason    = GetJSONValue(tradeOrderStr, "pattern_reason");
    string pattern_weight    = GetJSONValue(tradeOrderStr, "pattern_weight");
    string trade_style       = GetJSONValue(tradeOrderStr, "trade_style");
    string structure         = GetJSONValue(tradeOrderStr, "structure");
    string change_of_character = GetJSONValue(tradeOrderStr, "change_of_character");

    Print("--- Trade Signal ---");
    Print("Action: ", action);
    Print("Volume: ", DoubleToString(volume, 2));
    Print("Stop Loss: ", DoubleToString(stopLoss, 5));
    Print("Take Profit: ", DoubleToString(takeProfit, 5));
    Print("Confidence: ", DoubleToString(confidence, 1), "%");
    Print("Pattern: ", pattern);
    Print("Pattern Confirmed: ", pattern_confirmed);
    Print("Pattern Weight: ", pattern_weight);
    Print("Pattern Reason: ", pattern_reason);
    Print("Reason: ", reasoning);

    if(volume <= 0 || stopLoss <= 0 || takeProfit <= 0)
    {
        Print("Invalid trade parameters - skipping");
        return;
    }

    if(entry_status == "PLACE_LIMIT" && (entry_mode != "LIMIT" || entryPrice <= 0))
    {
        Print("Invalid PLACE_LIMIT signal (mode/price). Skipping trade.");
        return;
    }

    double lotStep = SymbolInfoDouble(g_tradeSymbol, SYMBOL_VOLUME_STEP);
    double minLot  = SymbolInfoDouble(g_tradeSymbol, SYMBOL_VOLUME_MIN);
    double maxLot  = SymbolInfoDouble(g_tradeSymbol, SYMBOL_VOLUME_MAX);

    volume = MathMax(minLot, MathMin(maxLot,
             MathRound(volume / lotStep) * lotStep));

    double ask = SymbolInfoDouble(g_tradeSymbol, SYMBOL_ASK);
    double bid = SymbolInfoDouble(g_tradeSymbol, SYMBOL_BID);

    bool   result  = false;
    string comment = StringFormat("DeepSeek XAU %.0f%%: %s", confidence, reasoning);

    int digits = (int)SymbolInfoInteger(g_tradeSymbol, SYMBOL_DIGITS);
    double point = SymbolInfoDouble(g_tradeSymbol, SYMBOL_POINT);
    int stopLevelPoints = (int)SymbolInfoInteger(g_tradeSymbol, SYMBOL_TRADE_STOPS_LEVEL);
    double minStopDistance = MathMax(stopLevelPoints * point, point * 10.0);

    // Keep a small buffer above broker minimum distance to reduce rejection risk.
    minStopDistance *= 1.2;

    if(execution_profile == "SCALP" && entry_mode == "LIMIT")
    {
        entry_mode = "MARKET";
        Print("SCALP profile override: forcing MARKET execution instead of LIMIT.");
    }

    // Hard single-entry rule: if any active position or pending exists, do not place a new order.
    int openCount = CountOpenPositions();
    int pendingCount = CountPendingOrders();
    if(openCount > 0 || pendingCount > 0)
    {
        Print("Single-entry policy: existing entry detected (open=", openCount,
              ", pending=", pendingCount, ") - skipping new order.");
        return;
    }

    bool pendingExists = HasPendingOrder();
    bool usePending = (entry_mode == "LIMIT" && entryPrice > 0 && !pendingExists);

    if(entry_mode == "LIMIT" && pendingExists)
        Print("Pending limit already exists; using interim market entry while waiting for limit tap.");

    double refPrice = 0.0;
    if(usePending)
        refPrice = entryPrice;
    else
        refPrice = (action == "BUY" ? ask : bid);

    bool isXau = (StringFind(StringToUpper(g_tradeSymbol), "XAU") >= 0 ||
                  StringFind(StringToUpper(g_tradeSymbol), "GOLD") >= 0);
    double pipSize = (isXau ? 0.1 : point);

    // Spread-aware floor: avoid placing SL inside normal XAU noise + spread.
    double spread = MathAbs(ask - bid);
    if(isXau)
    {
        double spreadFloor = spread * 3.0;
        double xauFloor = pipSize * 12.0;
        minStopDistance = MathMax(minStopDistance, MathMax(spreadFloor, xauFloor));
    }

    if(usePending && isXau)
    {
        double marketRef = (action == "BUY" ? ask : bid);
        double entryGap = MathAbs(entryPrice - marketRef);
        double maxEntryGap = MaxXauEntryGapPips * pipSize;
        if(entryGap > maxEntryGap)
        {
            Print("Pending entry gap too wide for XAU (",
                  DoubleToString(entryGap / pipSize, 1), " pips). Switching to MARKET entry.");
            usePending = false;
            refPrice = marketRef;
        }
    }

    double slDistance = MathAbs(refPrice - stopLoss);
    double tpDistance = MathAbs(takeProfit - refPrice);
    if(slDistance < minStopDistance)
        slDistance = minStopDistance;
    if(tpDistance < minStopDistance)
        tpDistance = minStopDistance;

    // Keep TP at a sensible RR so good entries are not wasted by too-tight targets.
    double minRr = (isXau ? 1.2 : 1.1);
    if(tpDistance < slDistance * minRr)
        tpDistance = slDistance * minRr;

    if(isXau)
    {
        double maxStopDistance = MaxXauStopPips * pipSize;
        double maxTpDistance = MaxXauTakeProfitPips * pipSize;
        if(maxStopDistance > 0.0 && slDistance > maxStopDistance)
        {
            Print("XAU SL distance capped from ",
                  DoubleToString(slDistance / pipSize, 1), " to ",
                  DoubleToString(MaxXauStopPips, 1), " pips");
            slDistance = maxStopDistance;
        }
        if(maxTpDistance > 0.0 && tpDistance > maxTpDistance)
        {
            Print("XAU TP distance capped from ",
                  DoubleToString(tpDistance / pipSize, 1), " to ",
                  DoubleToString(MaxXauTakeProfitPips, 1), " pips");
            tpDistance = maxTpDistance;
        }
    }

    if(action == "BUY")
    {
        stopLoss = NormalizeDouble(refPrice - slDistance, digits);
        takeProfit = NormalizeDouble(refPrice + tpDistance, digits);
    }
    else if(action == "SELL")
    {
        stopLoss = NormalizeDouble(refPrice + slDistance, digits);
        takeProfit = NormalizeDouble(refPrice - tpDistance, digits);
    }

    Print("Validated levels => Ref:", DoubleToString(refPrice, digits),
          " SL:", DoubleToString(stopLoss, digits),
          " TP:", DoubleToString(takeProfit, digits),
          " MinDist:", DoubleToString(minStopDistance, digits));

    if(usePending)
    {
        if(action == "BUY")
        {
            if(entryPrice < ask)
                result = trade.BuyLimit(volume, entryPrice, g_tradeSymbol, stopLoss, takeProfit, ORDER_TIME_GTC, 0, comment);
            else
                result = trade.Buy(volume, g_tradeSymbol, ask, stopLoss, takeProfit, comment);
        }
        else if(action == "SELL")
        {
            if(entryPrice > bid)
                result = trade.SellLimit(volume, entryPrice, g_tradeSymbol, stopLoss, takeProfit, ORDER_TIME_GTC, 0, comment);
            else
                result = trade.Sell(volume, g_tradeSymbol, bid, stopLoss, takeProfit, comment);
        }
    }
    else
    {
        if(action == "BUY")
            result = trade.Buy(volume, g_tradeSymbol, ask, stopLoss, takeProfit, comment);
        else if(action == "SELL")
            result = trade.Sell(volume, g_tradeSymbol, bid, stopLoss, takeProfit, comment);
    }

    if(result)
    {
        Print("Trade executed successfully!");
        dailyTrades++;

        g_lastAction = action;
        g_lastPattern = pattern;
        g_lastPatternConfirmed = pattern_confirmed;
        g_lastPatternReason = pattern_reason;
        g_lastPatternWeight = pattern_weight;
        g_lastTradeStyle = trade_style;
        g_lastStructure = structure;
        g_lastChoch = change_of_character;
        g_lastSignalVolume = volume;
        g_lastSignalStopLoss = stopLoss;
        g_lastSignalTakeProfit = takeProfit;
        g_lastSignalConfidence = confidence;
        g_lastEntryPrice = refPrice;
        g_lastEntryTime = TimeCurrent();
        g_lastPositionId = PositionIdFromDeal(trade.ResultDeal());

        SendTradeResult(volume, action, stopLoss, takeProfit, confidence,
                        pattern, pattern_confirmed, pattern_reason, pattern_weight, "entry", "unknown",
                        0.0, refPrice, 0, trade_style, structure, change_of_character, g_lastPositionId);
    }
    else
    {
        Print("Trade execution failed. Error: ", GetLastError(),
              " | RetCode: ", trade.ResultRetcode(),
              " | ", trade.ResultRetcodeDescription());
    }
}

//+------------------------------------------------------------------+
void SendTradeResult(double volume, string action,
                     double stopLoss, double takeProfit, double confidence,
                     string pattern, string pattern_confirmed, string pattern_reason,
                     string pattern_weight, string result, string outcome,
                     double pnl = 0.0, double close_price = 0.0, int hold_seconds = 0,
                     string trade_style = "", string structure = "", string change_of_character = "",
                     long position_id = 0)
{
    string url     = ServerURL + "/api/trade_result";
    string headers = "Content-Type: application/json\r\n";

    string safeSymbol = JsonEscape(g_tradeSymbol);
    string safeAction = JsonEscape(action);
    string safePattern = JsonEscape(pattern);
    string safePatternConfirmed = JsonEscape(pattern_confirmed);
    string safePatternReason = JsonEscape(pattern_reason);
    string safePatternWeight = JsonEscape(pattern_weight);
    string safeResult = JsonEscape(result);
    string safeOutcome = JsonEscape(outcome);
    string safeTradeStyle = JsonEscape(trade_style);
    string safeStructure = JsonEscape(structure);
    string safeChoch = JsonEscape(change_of_character);

    string json = StringFormat(
        "{\"symbol\":\"%s\",\"action\":\"%s\",\"volume\":%.2f,"
        "\"stop_loss\":%.5f,\"take_profit\":%.5f,\"confidence\":%.1f,"
        "\"pattern\":\"%s\",\"pattern_confirmed\":\"%s\","
        "\"pattern_reason\":\"%s\",\"pattern_weight\":\"%s\","
        "\"result\":\"%s\",\"outcome\":\"%s\","
        "\"pnl\":%.2f,\"close_price\":%.5f,\"hold_seconds\":%d,"
        "\"trade_style\":\"%s\",\"structure\":\"%s\",\"change_of_character\":\"%s\","
        "\"position_id\":%I64d,\"time\":\"%s\"}",
        safeSymbol, safeAction, volume, stopLoss, takeProfit, confidence,
        safePattern, safePatternConfirmed, safePatternReason, safePatternWeight,
        safeResult, safeOutcome,
        pnl, close_price, hold_seconds,
        safeTradeStyle, safeStructure, safeChoch,
        position_id, TimeToString(TimeCurrent())
    );

    char postData[];
    StringToCharArray(json, postData, 0, StringLen(json));

    char   resultData[];
    string respHeaders;

    int httpCode = WebRequest("POST", url, headers, ServerTimeout,
                              postData, resultData, respHeaders);

    Print(httpCode == -1
        ? "Failed to send trade result. Error: " + (string)GetLastError()
        : "Trade result sent OK");
}

//+------------------------------------------------------------------+
void OnTradeTransaction(const MqlTradeTransaction &trans,
                        const MqlTradeRequest &request,
                        const MqlTradeResult &result)
{
    EnsureDailyState();

    if(trans.type != TRADE_TRANSACTION_DEAL_ADD || trans.deal == 0)
        return;

    if(!HistoryDealSelect(trans.deal))
        return;

    string symbol = HistoryDealGetString(trans.deal, DEAL_SYMBOL);
    long magic = (long)HistoryDealGetInteger(trans.deal, DEAL_MAGIC);
    if(symbol != g_tradeSymbol || magic != MagicNumber)
        return;

    int entryType = (int)HistoryDealGetInteger(trans.deal, DEAL_ENTRY);
    datetime dealTime = (datetime)HistoryDealGetInteger(trans.deal, DEAL_TIME);
    double dealPrice = HistoryDealGetDouble(trans.deal, DEAL_PRICE);
    double dealVolume = HistoryDealGetDouble(trans.deal, DEAL_VOLUME);
    long positionId = (long)HistoryDealGetInteger(trans.deal, DEAL_POSITION_ID);

    if(entryType == DEAL_ENTRY_IN)
    {
        g_lastEntryTime = dealTime;
        g_lastEntryPrice = dealPrice;
        g_lastPositionId = positionId;
        return;
    }

    if(entryType != DEAL_ENTRY_OUT && entryType != DEAL_ENTRY_OUT_BY)
        return;

    if(g_lastReportedCloseDeal == trans.deal)
        return;
    g_lastReportedCloseDeal = trans.deal;

    double profit = HistoryDealGetDouble(trans.deal, DEAL_PROFIT)
                  + HistoryDealGetDouble(trans.deal, DEAL_SWAP)
                  + HistoryDealGetDouble(trans.deal, DEAL_COMMISSION);

    g_dailyRealizedPnl += profit;

    string outcome = "breakeven";
    if(profit > 0.0)
        outcome = "win";
    else if(profit < 0.0)
        outcome = "loss";

    int holdSeconds = 0;
    if(g_lastEntryTime > 0 && dealTime >= g_lastEntryTime)
        holdSeconds = (int)(dealTime - g_lastEntryTime);

    Print("Closed trade detected. Deal=", trans.deal,
          " PositionID=", positionId,
          " PnL=", DoubleToString(profit, 2),
          " DailyRealizedPnL=", DoubleToString(g_dailyRealizedPnl, 2),
          " Outcome=", outcome,
          " HoldSec=", holdSeconds);

    string pnlCapReason = "";
    if(IsDailyPnLCapReached(pnlCapReason))
        Print("Daily PnL cap reached after close event: ", pnlCapReason);

    SendTradeResult(
        dealVolume > 0.0 ? dealVolume : g_lastSignalVolume,
        g_lastAction,
        g_lastSignalStopLoss,
        g_lastSignalTakeProfit,
        g_lastSignalConfidence,
        g_lastPattern,
        g_lastPatternConfirmed,
        g_lastPatternReason,
        g_lastPatternWeight,
        "close",
        outcome,
        profit,
        dealPrice,
        holdSeconds,
        g_lastTradeStyle,
        g_lastStructure,
        g_lastChoch,
        positionId
    );
}

//+------------------------------------------------------------------+
void OnTimer()
{
    EnsureDailyState();

    string pnlCapReason = "";
    bool pnlCapHit = IsDailyPnLCapReached(pnlCapReason);
    Print("Status - Daily trades: ", dailyTrades, "/", MaxDailyTrades,
          " | Daily Realized PnL: ", DoubleToString(g_dailyRealizedPnl, 2),
          " | PnL cap hit: ", (pnlCapHit ? "YES" : "NO"),
          " | Equity: $", DoubleToString(AccountInfoDouble(ACCOUNT_EQUITY), 2),
          " | Open positions: ", PositionsTotal());

    // Run analysis on timer too, so the EA still requests decisions when ticks are sparse.
    RunAnalysisCycle("timer");
}
