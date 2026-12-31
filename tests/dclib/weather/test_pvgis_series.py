from datetime import UTC, datetime
import json
from urllib.parse import parse_qs, urlsplit

from dclib.weather.pvgis_series import fetch_pvgis_series, parse_pvgis_series


def test_request_parameters_and_parsed_utc_series() -> None:
    urls = []
    payload = {"outputs": {"hourly": [{"time": "20230601:1110", "P": 650.5},
                                      {"time": "20230601:1210", "P": 700.0}]}}

    def transport(url: str) -> bytes:
        urls.append(url)
        return json.dumps(payload).encode()

    series = parse_pvgis_series(
        fetch_pvgis_series(latitude=45.76, longitude=4.84, year=2023, transport=transport)
    )

    query = parse_qs(urlsplit(urls[0]).query)
    assert query["startyear"] == query["endyear"] == ["2023"]
    assert (query["angle"], query["aspect"], query["loss"]) == (["35.0"], ["0.0"], ["14.0"])
    assert series.index[1] == datetime(2023, 6, 1, 12, 10, tzinfo=UTC)
    assert series.tolist() == [650.5, 700.0]
