import requests
from django.conf import settings


def get_weather_for_city(city: str):
    """Return dict with keys: temp (C), humidity (%), rain (mm) or None on failure."""
    key = getattr(settings, "WEATHER_API_KEY", None)
    if not key or not city:
        return None

    try:
        url = "https://api.openweathermap.org/data/2.5/weather"
        params = {"q": city, "appid": key, "units": "metric"}
        resp = requests.get(url, params=params, timeout=6)
        resp.raise_for_status()
        j = resp.json()

        temp = j.get("main", {}).get("temp")
        humidity = j.get("main", {}).get("humidity")
        # rainfall may be under 'rain' (1h or 3h)
        rain = 0
        if "rain" in j:
            rain = j.get("rain", {}).get("1h", j.get("rain", {}).get("3h", 0))

        return {"temp": temp, "humidity": humidity, "rain": rain}
    except Exception:
        return None
