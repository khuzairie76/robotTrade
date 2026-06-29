//+------------------------------------------------------------------+
//|                                       DeepSeekTraderBTC.mq5      |
//|                              BTC VERSION - June 2026             |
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
input double   RiskPercent      = 0.5;                       // Risk per trade (%)
input int      MaxDailyTrades   = 500;                       // Max daily trades
input double   DailyProfitTarget = 0.0;                      // Daily profit target in account currency (0 = disabled)
input double   DailyMaxLoss      = 0.0;                      // Daily max loss in account currency (0 = disabled)
input int      MagicNumber      = 2024002;                   // EA Magic Number
input int      MaxBars          = 100;                       // Bars for analysis
input int      ServerTimeout    = 5000;                      // Server timeout (ms)
input int      CheckInterval    = 300;                       // Seconds between checks
input ENUM_TIMEFRAMES DadTimeframe     = PERIOD_D1;          // Higher timeframe (Dad)
input ENUM_TIMEFRAMES MotherTimeframe  = PERIOD_H4;          // Bias timeframe (Mother)
input ENUM_TIMEFRAMES BabyTimeframe    = PERIOD_H1;          // Setup timeframe (Baby)
input ENUM_TIMEFRAMES TriggerTimeframe = PERIOD_M15;         // Entry timeframe (Trigger)

CTrade trade;
CPositionInfo positionInfo;
COrderInfo orderInfo;

datetime lastCheck     = 0;
int      dailyTrades   = 0;
double   currentEquity = 0;
double   dayStartEquity = 0;
int      dayMarker      = -1;
bool     dailyStopTriggered = false;
string   dailyStopReason    = "";

char   g_resultData[];
string g_responseHeaders;
string g_tradeSymbol = "";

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

    // Common broker case: chart has prefix/suffix (e.g. #BTCUSD, BTCUSD.a).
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

    MqlDateTime dt;
    TimeCurrent(dt);
    dayMarker = dt.day_of_year;
    dayStartEquity = AccountInfoDouble(ACCOUNT_EQUITY);
    dailyStopTriggered = false;
    dailyStopReason = "";

    EventSetTimer(60);
    trade.SetExpertMagicNumber(MagicNumber);

    Print("=== DeepSeek Trader EA BTC v1.00 ===");
    Print("Chart Symbol: ", _Symbol);
    Print("Trade Symbol: ", g_tradeSymbol);
    Print("Timeframe: ", EnumToString(TradeTimeframe));
    Print("Risk/trade: ", DoubleToString(RiskPercent, 1), "%");
    Print("Server: ", ServerURL);
    Print("Check every: ", CheckInterval, " seconds");
    Print("Daily profit target: ", DoubleToString(DailyProfitTarget, 2),
          " | Daily max loss: ", DoubleToString(DailyMaxLoss, 2));
    Print("Day start equity baseline: ", DoubleToString(dayStartEquity, 2));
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
    Print("DeepSeek Trader BTC EA removed. Reason: ", reason);
}

//+------------------------------------------------------------------+
void OnTick()
{
    if(!IsTradingAllowed())
        return;

    MqlDateTime dt;
    TimeCurrent(dt);
    if(dayMarker != dt.day_of_year)
    {
        dailyTrades = 0;
        dayMarker = dt.day_of_year;
        dayStartEquity = AccountInfoDouble(ACCOUNT_EQUITY);
        dailyStopTriggered = false;
        dailyStopReason = "";
        Print("New day - daily trade counter reset");
        Print("New day equity baseline: ", DoubleToString(dayStartEquity, 2));
    }

    if(IsDailyPnLLimitReached())
        return;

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
bool IsDailyPnLLimitReached()
{
    double dayPnL = AccountInfoDouble(ACCOUNT_EQUITY) - dayStartEquity;

    if(DailyProfitTarget > 0.0 && dayPnL >= DailyProfitTarget)
    {
        if(!dailyStopTriggered)
        {
            dailyStopTriggered = true;
            dailyStopReason = StringFormat("Daily profit target reached (PnL %.2f / Target %.2f)", dayPnL, DailyProfitTarget);
            Print(dailyStopReason, " - trading paused until next day.");
        }
        return true;
    }

    if(DailyMaxLoss > 0.0 && dayPnL <= -DailyMaxLoss)
    {
        if(!dailyStopTriggered)
        {
            dailyStopTriggered = true;
            dailyStopReason = StringFormat("Daily max loss reached (PnL %.2f / MaxLoss %.2f)", dayPnL, DailyMaxLoss);
            Print(dailyStopReason, " - trading paused until next day.");
        }
        return true;
    }

    return false;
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
    string comment = StringFormat("DeepSeek BTC %.0f%%: %s", confidence, reasoning);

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

    bool pendingExists = HasPendingOrder();
    bool usePending = (entry_mode == "LIMIT" && entryPrice > 0 && !pendingExists);

    if(entry_mode == "LIMIT" && pendingExists)
        Print("Pending limit already exists; using interim market entry while waiting for limit tap.");

    double refPrice = 0.0;
    if(usePending)
        refPrice = entryPrice;
    else
        refPrice = (action == "BUY" ? ask : bid);

    double slDistance = MathAbs(refPrice - stopLoss);
    double tpDistance = MathAbs(takeProfit - refPrice);
    if(slDistance < minStopDistance)
        slDistance = minStopDistance;
    if(tpDistance < minStopDistance)
        tpDistance = minStopDistance;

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
    double dayPnL = AccountInfoDouble(ACCOUNT_EQUITY) - dayStartEquity;
    Print("Status - Daily trades: ", dailyTrades, "/", MaxDailyTrades,
          " | Equity: $", DoubleToString(AccountInfoDouble(ACCOUNT_EQUITY), 2),
          " | DayPnL: ", DoubleToString(dayPnL, 2),
          " | DailyStop: ", (dailyStopTriggered ? "YES" : "NO"),
          " | Open positions: ", PositionsTotal());
}
