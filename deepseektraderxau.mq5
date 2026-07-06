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

input string   ServerURL        = "http://127.0.0.1:5000";  // DeepSeek Server URL
input string   TradeSymbol      = "";                       // Leave empty to use chart symbol
input ENUM_TIMEFRAMES TradeTimeframe = PERIOD_H1;            // Trading Timeframe
input double   RiskPercent      = 0.3;                       // Risk per trade (%)
input int      MaxDailyTrades   = 20;                       // Max daily trades
input int      MagicNumber      = 2024002;                   // EA Magic Number
input int      MaxBars          = 100;                       // Bars for analysis
input int      ServerTimeout    = 5000;                      // Server timeout (ms)
input int      CheckInterval    = 300;                       // Seconds between checks
input ENUM_TIMEFRAMES DadTimeframe     = PERIOD_D1;          // Higher timeframe (Dad)
input ENUM_TIMEFRAMES MotherTimeframe  = PERIOD_H4;          // Bias timeframe (Mother)
input ENUM_TIMEFRAMES BabyTimeframe    = PERIOD_H1;          // Setup timeframe (Baby)
input ENUM_TIMEFRAMES TriggerTimeframe = PERIOD_M15;         // Entry timeframe (Trigger)
input double   MaxXauStopPips   = 60.0;                      // Hard max stop distance for XAU (pips)
input double   MaxXauTakeProfitPips = 120.0;                 // Hard max TP distance for XAU (pips)
input double   MaxXauEntryGapPips = 35.0;                    // Max pending entry gap from market for XAU (pips)
input int      PendingOrderMaxMinutes = 45;                  // Auto-cancel untouched pending orders after N minutes
input double   MaxDailyLossPnl  = 150.0;                    // Stop new trades when daily PnL <= -value
input double   MaxDailyProfitPnl = 3000.0;                   // Stop new trades when daily PnL >= value

CTrade trade;
CPositionInfo positionInfo;
COrderInfo orderInfo;

datetime lastCheck     = 0;
int      dailyTrades   = 0;
double   currentEquity = 0;
double   dayStartEquity = 0;
double   dailyPnl = 0;
bool     dailyPnlBlockedLogged = false;

char   g_resultData[];
string g_responseHeaders;
string g_tradeSymbol = "";

bool IsDailyPnlBlocked(bool logIfBlocked = true)
{
    if(MaxDailyLossPnl > 0.0 && dailyPnl <= -MaxDailyLossPnl)
    {
        if(logIfBlocked && !dailyPnlBlockedLogged)
        {
            Print("Daily PnL loss limit reached: ", DoubleToString(dailyPnl, 2),
                  " <= -", DoubleToString(MaxDailyLossPnl, 2), " | Trading paused for today");
            dailyPnlBlockedLogged = true;
        }
        return true;
    }

    if(MaxDailyProfitPnl > 0.0 && dailyPnl >= MaxDailyProfitPnl)
    {
        if(logIfBlocked && !dailyPnlBlockedLogged)
        {
            Print("Daily PnL profit target reached: ", DoubleToString(dailyPnl, 2),
                  " >= ", DoubleToString(MaxDailyProfitPnl, 2), " | Trading paused for today");
            dailyPnlBlockedLogged = true;
        }
        return true;
    }

    return false;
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
    currentEquity = AccountInfoDouble(ACCOUNT_EQUITY);
    dayStartEquity = currentEquity;
    dailyPnl = 0.0;

    EventSetTimer(60);
    trade.SetExpertMagicNumber(MagicNumber);

    Print("=== DeepSeek Trader EA XAU v1.00 ===");
    Print("Chart Symbol: ", _Symbol);
    Print("Trade Symbol: ", g_tradeSymbol);
    Print("Timeframe: ", EnumToString(TradeTimeframe));
    Print("Risk/trade: ", DoubleToString(RiskPercent, 1), "%");
    Print("Server: ", ServerURL);
    Print("Check every: ", CheckInterval, " seconds");
    Print("Daily PnL caps: loss=$", DoubleToString(MaxDailyLossPnl, 2),
          " profit=$", DoubleToString(MaxDailyProfitPnl, 2));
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
    if(!IsTradingAllowed())
        return;

    currentEquity = AccountInfoDouble(ACCOUNT_EQUITY);
    dailyPnl = currentEquity - dayStartEquity;

    MqlDateTime dt;
    TimeCurrent(dt);
    static int lastDay = -1;
    if(dt.day != lastDay)
    {
        dailyTrades = 0;
        lastDay = dt.day;
        dayStartEquity = currentEquity;
        dailyPnl = 0.0;
        dailyPnlBlockedLogged = false;
        Print("New day - daily trade counter reset");
    }

    if(IsDailyPnlBlocked())
        return;

    // Clean up stale pending entries so the EA can request fresh setups.
    DeleteStalePendingOrders();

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

bool IsEntryLimitOrder(ENUM_ORDER_TYPE orderType)
{
    return (orderType == ORDER_TYPE_BUY_LIMIT ||
            orderType == ORDER_TYPE_SELL_LIMIT);
}

bool HasPendingOrder()
{
    for(int i = OrdersTotal() - 1; i >= 0; i--)
    {
        if(orderInfo.SelectByIndex(i))
        {
            if(orderInfo.Symbol() == g_tradeSymbol &&
               orderInfo.Magic() == MagicNumber &&
               IsEntryLimitOrder(orderInfo.OrderType()))
                return true;
        }
    }
    return false;
}

bool DeletePendingOrders()
{
    bool deleted = false;
    for(int i = OrdersTotal() - 1; i >= 0; i--)
    {
        if(orderInfo.SelectByIndex(i))
        {
            if(orderInfo.Symbol() == g_tradeSymbol &&
               orderInfo.Magic() == MagicNumber &&
               IsEntryLimitOrder(orderInfo.OrderType()))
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
               orderInfo.Magic() == MagicNumber &&
               IsEntryLimitOrder(orderInfo.OrderType()))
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
        Print("Server returned HTTP ", httpCode);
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

    string resp = CharArrayToString(resultData, 0, ArraySize(resultData));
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
    if(IsDailyPnlBlocked())
    {
        Print("Trade blocked by daily PnL guardrail.");
        return;
    }

    string action      = GetJSONValue(tradeOrderStr, "action");
    double volume      = StringToDouble(GetJSONValue(tradeOrderStr, "volume"));
    double stopLoss    = StringToDouble(GetJSONValue(tradeOrderStr, "stop_loss"));
    double takeProfit  = StringToDouble(GetJSONValue(tradeOrderStr, "take_profit"));
    double confidence  = StringToDouble(GetJSONValue(tradeOrderStr, "confidence"));
    string entry_mode  = GetJSONValue(tradeOrderStr, "entry_mode");
    double entryPrice  = StringToDouble(GetJSONValue(tradeOrderStr, "entry_price"));
    string execution_profile = GetJSONValue(tradeOrderStr, "execution_profile");
    string reasoning   = GetJSONValue(tradeOrderStr, "reasoning");
    string pattern     = GetJSONValue(tradeOrderStr, "pattern");
    string pattern_confirmed = GetJSONValue(tradeOrderStr, "pattern_confirmed");
    string pattern_reason    = GetJSONValue(tradeOrderStr, "pattern_reason");
    string pattern_weight    = GetJSONValue(tradeOrderStr, "pattern_weight");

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

    bool usePending = (entry_mode == "LIMIT" && entryPrice > 0);
    if(usePending && HasPendingOrder())
    {
        Print("Existing pending limit found; replacing it with latest AI entry.");
        if(!DeletePendingOrders())
        {
            Print("Failed to replace existing pending limit; skipping this entry signal.");
            return;
        }
    }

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
        SendTradeResult(volume, action, stopLoss, takeProfit, confidence,
                        pattern, pattern_confirmed, pattern_reason, pattern_weight, "entry", "unknown");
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
                     string pattern_weight, string result, string outcome)
{
    string url     = ServerURL + "/api/trade_result";
    string headers = "Content-Type: application/json\r\n";

    string json = StringFormat(
        "{\"symbol\":\"%s\",\"action\":\"%s\",\"volume\":%.2f,"
        "\"stop_loss\":%.5f,\"take_profit\":%.5f,\"confidence\":%.1f,"
        "\"pattern\":\"%s\",\"pattern_confirmed\":\"%s\","
        "\"pattern_reason\":\"%s\",\"pattern_weight\":\"%s\","
        "\"result\":\"%s\",\"outcome\":\"%s\",\"time\":\"%s\"}",
        g_tradeSymbol, action, volume, stopLoss, takeProfit, confidence,
        pattern, pattern_confirmed, pattern_reason, pattern_weight,
        result, outcome, TimeToString(TimeCurrent())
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
void OnTimer()
{
    currentEquity = AccountInfoDouble(ACCOUNT_EQUITY);
    dailyPnl = currentEquity - dayStartEquity;

    Print("Status - Daily trades: ", dailyTrades, "/", MaxDailyTrades,
          " | Equity: $", DoubleToString(currentEquity, 2),
          " | Daily PnL: $", DoubleToString(dailyPnl, 2),
          " | PnL Caps(L/P): $", DoubleToString(MaxDailyLossPnl, 2), "/$", DoubleToString(MaxDailyProfitPnl, 2),
          " | Open positions: ", PositionsTotal());
}
