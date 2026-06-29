//+------------------------------------------------------------------+
//|                                          DeepSeekTrader.mq5      |
//|                              FIXED VERSION - June 2025           |
//|  Fixes:                                                          |
//|   1. CharArrayToString used HTTP status code as length (bug)     |
//|   2. Price array order (ArraySetAsSeries removed — Python needs  |
//|      oldest-first, but we now let Python do the reversal)        |
//|   3. Timer logging improved                                      |
//+------------------------------------------------------------------+
#property copyright "Nur Khuzairie Zakwan"
#property link      "https://your-website.com"
#property version   "1.01"

#include <Trade\Trade.mqh>
#include <Trade\PositionInfo.mqh>
#include <Trade\OrderInfo.mqh>

input string   ServerURL        = "http://127.0.0.1:5000";  // DeepSeek Server URL
input string   TradeSymbol      = "XAUUSD";                  // Trading Symbol
input ENUM_TIMEFRAMES TradeTimeframe = PERIOD_H1;            // Trading Timeframe
input double   RiskPercent      = 0.5;                       // Risk per trade (%)
input int      MaxDailyTrades   = 500;                        // Max daily trades
input int      MagicNumber      = 2024001;                   // EA Magic Number
input int      MaxBars          = 100;                       // Bars for analysis
input int      ServerTimeout    = 5000;                      // Server timeout (ms)
input int      CheckInterval    = 300;                       // Seconds between checks

CTrade trade;
CPositionInfo positionInfo;
COrderInfo orderInfo;

datetime lastCheck    = 0;
int      dailyTrades  = 0;
double   currentEquity = 0;

char   g_resultData[];
string g_responseHeaders;

//+------------------------------------------------------------------+
int OnInit()
{
    EventSetTimer(60);
    trade.SetExpertMagicNumber(MagicNumber);

    Print("=== DeepSeek Trader EA v1.01 FIXED ===");
    Print("Symbol: ",        TradeSymbol);
    Print("Timeframe: ",     EnumToString(TradeTimeframe));
    Print("Risk/trade: ",    DoubleToString(RiskPercent, 1), "%");
    Print("Server: ",        ServerURL);
    Print("Check every: ",   CheckInterval, " seconds");

    // Quick health check on startup
    CheckServerHealth();

    return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
    EventKillTimer();
    Print("DeepSeek Trader EA removed. Reason: ", reason);
}

//+------------------------------------------------------------------+
void OnTick()
{
    if(!IsTradingAllowed())
        return;

    // Reset daily counter at midnight
    MqlDateTime dt;
    TimeCurrent(dt);
    static int lastDay = -1;
    if(dt.day != lastDay)
    {
        dailyTrades = 0;
        lastDay = dt.day;
        Print("New day — daily trade counter reset");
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
            if(positionInfo.Symbol() == TradeSymbol &&
               positionInfo.Magic() == MagicNumber)
                return true;
        }
    }
    return false;
}

bool CloseOpenPosition()
{
    Print("CloseOpenPosition() called, but early exits are disabled in this EA.");
    return false;
}

//+------------------------------------------------------------------+
// BUG FIX: Removed ArraySetAsSeries so index 0 = OLDEST bar.
// Python's pandas expects chronological order (oldest first).
// Previously ArraySetAsSeries(rates, true) sent newest-first,
// making all indicators calculated on reversed data.
// NOTE: The fixed Python server also reverses incoming data as a
// safety net, so both old and new EA versions are handled correctly.
//+------------------------------------------------------------------+
string PrepareMarketData()
{
    MqlRates rates[];

    // IMPORTANT: We want chronological order
    // rates[0] = oldest bar, rates[MaxBars-1] = newest bar
    ArraySetAsSeries(rates, false);

    int copied = CopyRates(TradeSymbol, TradeTimeframe, 0, MaxBars, rates);

    if(copied < MaxBars)
    {
        Print("Failed to copy rates. Bars copied: ", copied,
              " Error: ", GetLastError());
        return "";
    }

    // Debug logging
    Print("=== SENDING TO SERVER ===");
    Print("Bars copied: ", copied);
    Print("Bar 0 (oldest) time: ", TimeToString(rates[0].time));
    Print("Bar 0 (oldest) close: ", rates[0].close);

    Print("Bar ", MaxBars - 1, " (newest) time: ",
          TimeToString(rates[MaxBars - 1].time));
    Print("Bar ", MaxBars - 1, " (newest) close: ",
          rates[MaxBars - 1].close);

    Print("Current Bid: ",
          SymbolInfoDouble(TradeSymbol, SYMBOL_BID));
    Print("Current Ask: ",
          SymbolInfoDouble(TradeSymbol, SYMBOL_ASK));

    // Build OHLC array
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

    // Build volume array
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

    currentEquity = AccountInfoDouble(ACCOUNT_EQUITY);

    string json = StringFormat(
        "{\"symbol\":\"%s\","
        "\"timeframe\":\"%s\","
        "\"equity\":%.2f,"
        "\"bid\":%.5f,"
        "\"ask\":%.5f,"
        "\"prices\":%s,"
        "\"volumes\":%s}",
        TradeSymbol,
        EnumToString(TradeTimeframe),
        currentEquity,
        SymbolInfoDouble(TradeSymbol, SYMBOL_BID),
        SymbolInfoDouble(TradeSymbol, SYMBOL_ASK),
        prices,
        volumes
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

    // BUG FIX: Use ArraySize(g_resultData) for actual byte count.
    // Previously used httpCode (200) as length — only read 200 chars!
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
        Print("Health check failed — server may not be running");
        Print("Start the Python server: python deepseek_trader_fixed.py");
        return;
    }

    string resp = CharArrayToString(resultData, 0, ArraySize(resultData));
    Print("Server health: ", resp);
}

//+------------------------------------------------------------------+
// Simple JSON helpers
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
    string pattern = GetJSONValue(tradeOrderStr, "pattern");
    string pattern_confirmed = GetJSONValue(tradeOrderStr, "pattern_confirmed");
    string pattern_reason = GetJSONValue(tradeOrderStr, "pattern_reason");
    string pattern_weight = GetJSONValue(tradeOrderStr, "pattern_weight");

    if(suggested_sl != "")
        Print("Suggested SL pips: ", suggested_sl);
    if(suggested_tp != "")
        Print("Suggested TP pips: ", suggested_tp);
    if(pattern != "")
        Print("Pattern: ", pattern, " | Confirmed: ", pattern_confirmed, " | Reason: ", pattern_reason, " | Weight: ", pattern_weight);

    if(HasOpenPosition())
    {
        Print("Open position exists; ignoring new entry signal.");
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
    string reasoning   = GetJSONValue(tradeOrderStr, "reasoning");
    string pattern     = GetJSONValue(tradeOrderStr, "pattern");
    string pattern_confirmed = GetJSONValue(tradeOrderStr, "pattern_confirmed");
    string pattern_reason    = GetJSONValue(tradeOrderStr, "pattern_reason");
    string pattern_weight    = GetJSONValue(tradeOrderStr, "pattern_weight");

    Print("--- Trade Signal ---");
    Print("Action: ",           action);
    Print("Volume: ",           DoubleToString(volume, 2));
    Print("Stop Loss: ",        DoubleToString(stopLoss, 5));
    Print("Take Profit: ",      DoubleToString(takeProfit, 5));
    Print("Confidence: ",       DoubleToString(confidence, 1), "%");
    Print("Pattern: ",          pattern);
    Print("Pattern Confirmed: ", pattern_confirmed);
    Print("Pattern Weight: ",    pattern_weight);
    Print("Pattern Reason: ",    pattern_reason);
    Print("Reason: ",           reasoning);

    if(volume <= 0 || stopLoss <= 0 || takeProfit <= 0)
    {
        Print("Invalid trade parameters — skipping");
        return;
    }

    double lotStep = SymbolInfoDouble(TradeSymbol, SYMBOL_VOLUME_STEP);
    double minLot  = SymbolInfoDouble(TradeSymbol, SYMBOL_VOLUME_MIN);
    double maxLot  = SymbolInfoDouble(TradeSymbol, SYMBOL_VOLUME_MAX);

    volume = MathMax(minLot, MathMin(maxLot,
             MathRound(volume / lotStep) * lotStep));

    double ask = SymbolInfoDouble(TradeSymbol, SYMBOL_ASK);
    double bid = SymbolInfoDouble(TradeSymbol, SYMBOL_BID);

    bool   result  = false;
    string comment = StringFormat("DeepSeek %.0f%%: %s", confidence, reasoning);

    if(action == "BUY")
        result = trade.Buy(volume, TradeSymbol, ask, stopLoss, takeProfit, comment);
    else if(action == "SELL")
        result = trade.Sell(volume, TradeSymbol, bid, stopLoss, takeProfit, comment);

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
        TradeSymbol, action, volume, stopLoss, takeProfit, confidence,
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
    Print("Status — Daily trades: ", dailyTrades, "/", MaxDailyTrades,
          " | Equity: $", DoubleToString(AccountInfoDouble(ACCOUNT_EQUITY), 2),
          " | Open positions: ", PositionsTotal());
}