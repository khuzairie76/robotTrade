import http.client, json
bars=[]
price=2100.0
for i in range(60):
    open_p = price + (0.5 if i % 2 == 0 else -0.4)
    high_p = open_p + 2.5
    low_p = open_p - 2.0
    close_p = open_p + (1.0 if i % 3 != 0 else -1.5)
    bars.append([round(open_p,2), round(high_p,2), round(low_p,2), round(close_p,2)])
    price = close_p
body={
    'symbol':'XAUUSD',
    'timeframe':'H1',
    'equity':100000,
    'prices':bars,
    'volumes':[1000 + i*10 for i in range(len(bars))]
}
conn = http.client.HTTPConnection('127.0.0.1', 5000, timeout=20)
conn.request('POST', '/api/analyze', body=json.dumps(body), headers={'Content-Type':'application/json'})
res = conn.getresponse()
print('STATUS', res.status)
print(res.read().decode())
