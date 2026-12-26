from functools import lru_cache

import pandas as pd
import pandas_market_calendars as mcal

CALENDARS = {
    "": "NYSE",  # US
    # Americas
    "TO": "XTSE",  # Toronto
    "V": "XTSE",  # TSX Venture
    "NE": "XTSE",  # Cboe Canada
    "CN": "XTSE",  # Canadian Securities Exchange
    "MX": "XMEX",  # Mexico
    "SA": "BVMF",  # Brazil
    "BA": "XBUE",  # Argentina
    "SN": "XSGO",  # Chile
    "CL": "XBOG",  # Colombia
    "LM": "XLIM",  # Peru
    # Europe
    "L": "XLON",  # London
    "IL": "XLON",  # London International Order Book
    "IR": "XDUB",  # Ireland
    "DE": "XETR",  # Germany (Xetra)
    "F": "XFRA",  # Frankfurt
    "DU": "XDUS",  # Düsseldorf
    "HM": "XHAM",  # Hamburg
    "SG": "XSTU",  # Stuttgart
    "PA": "XPAR",  # Paris
    "AS": "XAMS",  # Amsterdam
    "BR": "XBRU",  # Brussels
    "LS": "XLIS",  # Lisbon
    "MC": "XMAD",  # Madrid
    "MI": "XMIL",  # Milan
    "SW": "XSWX",  # Switzerland
    "VI": "XWBO",  # Vienna
    "ST": "XSTO",  # Stockholm
    "CO": "XCSE",  # Copenhagen
    "HE": "XHEL",  # Helsinki
    "OL": "XOSL",  # Oslo
    "IC": "XICE",  # Iceland
    "TL": "XTAL",  # Tallinn
    "RG": "XRIS",  # Riga
    "VS": "XLIT",  # Vilnius
    "WA": "XWAR",  # Warsaw
    "PR": "XPRA",  # Prague
    "BD": "XBUD",  # Budapest
    "RO": "XBSE",  # Bucharest
    "AT": "ASEX",  # Athens
    "IS": "XIST",  # Istanbul
    # Middle East & Africa
    "TA": "XTAE",  # Tel Aviv
    "SR": "XSAU",  # Saudi Arabia
    "AE": "XDFM",  # Dubai
    "JO": "XJSE",  # Johannesburg
    # Asia-Pacific
    "T": "XTKS",  # Tokyo
    "KS": "XKRX",  # South Korea (KOSPI)
    "KQ": "XKRX",  # South Korea (KOSDAQ)
    "HK": "XHKG",  # Hong Kong
    "SS": "XSHG",  # Shanghai
    "SZ": "XSHG",  # Shenzhen
    "TW": "XTAI",  # Taiwan
    "TWO": "XTAI",  # Taiwan OTC
    "SI": "XSES",  # Singapore
    "KL": "XKLS",  # Malaysia
    "BK": "XBKK",  # Thailand
    "JK": "XIDX",  # Indonesia
    "PS": "XPHS",  # Philippines
    "NS": "XNSE",  # India (NSE)
    "BO": "XBOM",  # India (BSE)
    "KA": "XKAR",  # Pakistan
    "AX": "XASX",  # Australia
    "NZ": "XNZE",  # New Zealand
}


@lru_cache
def _get_calendar(name: str) -> mcal.MarketCalendar:
    return mcal.get_calendar(name)


def future_timestamps(ticker: str, past: pd.Series, count: int) -> pd.Series:
    _, dot, suffix = ticker.rpartition(".")
    suffix = suffix.upper() if dot else ""
    name = None if "=" in ticker else CALENDARS.get(suffix)
    calendar = _get_calendar(name) if name else None
    tz = calendar.tz if calendar else "UTC"

    last = past.iloc[-1]
    local = past[past > last - pd.Timedelta(days=7)].dt.tz_convert(tz)
    # Infer intraday bar start times from recent data rather than assuming exchange alignment
    bar_times = sorted(set(local.dt.time))

    start = local.iloc[-1].date()
    end = start + pd.Timedelta(days=30)
    if calendar:
        closes = calendar.schedule(start_date=start, end_date=end)["market_close"]
    else:
        # Unmapped exchanges (e.g. .VN) and FX/futures ("="): skip weekends only
        closes = pd.Series(pd.Timestamp.max.tz_localize("UTC"), index=pd.bdate_range(start, end))

    future = []
    for day, market_close in closes.items():
        for bar_time in bar_times:
            timestamp = pd.Timestamp.combine(day.date(), bar_time).tz_localize(tz).tz_convert("UTC")
            # Drop bars at or after market_close on early-close days
            if last < timestamp < market_close:
                future.append(timestamp)
                if len(future) == count:
                    return pd.Series(future)

    return pd.Series(future)
