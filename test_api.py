import requests
try:
    res = requests.post('http://localhost:5000/analyze', json={
        "native_state": "Andhra Pradesh",
        "compare_states": [],
        "year_range": "2021-2026",
        "days": 5
    })
    print(res.status_code)
    print(res.text)
except Exception as e:
    print("Error:", e)
