"""
공동주택 세대당 가스 사용량 분석 대시보드 (Streamlit + BigQuery)

실행:  streamlit run app.py
필요:  pip install streamlit pandas "altair>=5" google-cloud-bigquery db-dtypes pyarrow

인증(둘 중 하나)
  1) .streamlit/secrets.toml (또는 Streamlit Cloud의 Secrets)에 [gcp_service_account] 입력
  2) 또는 로컬에서  gcloud auth application-default login  후 실행
"""

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from google.cloud import bigquery
from google.oauth2 import service_account

# ──────────────────────────────────────────────────────────────
# 설정
# ──────────────────────────────────────────────────────────────
PROJECT = "dse-marketing"
DATASET = f"{PROJECT}.sales"

AREA_BINS = [0, 20, 30, 40, 50, np.inf]  # 단지 내 세대 평균 '공급평형' 구간 [a, b)  (공급면적 ≈ 평형×3.3㎡)
AREA_LABELS = [
    "10평형대 (공급 66㎡ 미만)",
    "20평형대 (공급 66~99㎡)",
    "30평형대 (공급 99~132㎡)",
    "40평형대 (공급 132~165㎡)",
    "50평형 이상 (공급 165㎡ 이상)",
]
AREA_NONE = "면적 미등록"
BUILT_NONE = "미상"
TTM = "최근12개월"

W_AVG = "세대수 가중평균"
S_AVG = "단지 단순평균"
S_MED = "단지 중앙값"

st.set_page_config(page_title="공동주택 가스 사용량", page_icon="🔥", layout="wide")

# ──────────────────────────────────────────────────────────────
# 디자인 (색·차트 스타일)
# ──────────────────────────────────────────────────────────────
# charts-begin
INK = "#191919"      # 본문 글자
INK2 = "#666666"     # 보조 글자 (축, 범례, 부제)
GRID = "#e7e7e7"     # 눈금선
AXIS = "#c2c2c2"     # 기준선
SURFACE = "#ffffff"  # 차트 바탕
# 범주형 색: 순서가 고정된 8색 (색각이상 검증 통과 순서, 9번째부터는 쓰지 않음)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FONT = 'system-ui, -apple-system, "Segoe UI", "Malgun Gothic", "Apple SD Gothic Neo", sans-serif'


def style(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    """모든 차트에 같은 모양(얇은 눈금, 조용한 축, 위쪽 범례)을 입힌다."""
    return (
        chart.configure(background=SURFACE)
        .configure_view(stroke=None)
        .configure_axis(
            domainColor=AXIS, tickColor=AXIS, gridColor=GRID, gridWidth=1,
            labelColor=INK2, titleColor=INK2, labelFont=FONT, titleFont=FONT,
            labelFontSize=12, titleFontSize=12, titleFontWeight="normal", labelPadding=6,
        )
        .configure_legend(
            orient="top", direction="horizontal", title=None, labelColor=INK, labelFont=FONT,
            labelFontSize=12, symbolStrokeWidth=3, symbolSize=120, columnPadding=14, padding=0,
        )
    )


def bar_chart(df: pd.DataFrame, unit_label: str, ref=None, height=320):
    """단일 계열 막대 (열: 그룹, 값). 그룹이 8개 초과면 가로 막대."""
    order = df["그룹"].tolist()
    n = len(order)
    horizontal = n > 8
    vmax = float(df["값"].abs().max()) if n else 0
    fmt = ",.0f" if vmax >= 100 else ",.1f"
    tip = [alt.Tooltip("그룹:N", title="구분"), alt.Tooltip("값:Q", title=unit_label, format=",.1f")]

    if horizontal:
        enc = dict(
            y=alt.Y("그룹:N", sort=order, title=None, axis=alt.Axis(grid=False, ticks=False, labelLimit=180)),
            x=alt.X("값:Q", title=unit_label, axis=alt.Axis(format=",.0f", grid=True)),
            tooltip=tip,
        )
        bars = alt.Chart(df).mark_bar(size=16, color=SERIES[0], cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(**enc)
        layers = [bars]
        if n <= 14:
            layers.append(
                alt.Chart(df).mark_text(align="left", dx=6, color=INK, font=FONT, fontSize=12)
                .encode(y=alt.Y("그룹:N", sort=order), x="값:Q", text=alt.Text("값:Q", format=fmt))
            )
        if ref is not None:
            layers.append(alt.Chart(pd.DataFrame({"r": [ref]})).mark_rule(color=INK2, strokeWidth=1).encode(x="r:Q"))
        h = max(height, n * 26 + 60)
    else:
        enc = dict(
            x=alt.X("그룹:N", sort=order, title=None, axis=alt.Axis(grid=False, ticks=False, labelAngle=0, labelLimit=200, labelFontSize=10,
                         labelExpr="split(replace(replace(datum.label, ' (', '|('), ' / ', '|'), '|')")),
            y=alt.Y("값:Q", title=unit_label, axis=alt.Axis(format=",.0f")),
            tooltip=tip,
        )
        bars = alt.Chart(df).mark_bar(size=24, color=SERIES[0], cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(**enc)
        layers = [bars]
        layers.append(
            alt.Chart(df).mark_text(baseline="bottom", dy=-6, color=INK, font=FONT, fontSize=12)
            .encode(x=alt.X("그룹:N", sort=order), y="값:Q", text=alt.Text("값:Q", format=fmt))
        )
        if ref is not None:
            layers.append(alt.Chart(pd.DataFrame({"r": [ref]})).mark_rule(color=INK2, strokeWidth=1).encode(y="r:Q"))
        h = height
    return style(alt.layer(*layers).properties(height=h))


def line_chart(long_df: pd.DataFrame, unit_label: str, slots: dict, x_title=None, height=320):
    """연도별 추이 (열: 연도, 그룹, 값). slots: {그룹: 색}. 선 2px, 점 8px + 흰 테두리."""
    groups = list(slots.keys())
    scale = alt.Scale(domain=groups, range=[slots[g] for g in groups])
    color = alt.Color("그룹:N", scale=scale, legend=alt.Legend(title=None) if len(groups) > 1 else None)
    base = alt.Chart(long_df).encode(
        x=alt.X("연도:O", title=x_title, axis=alt.Axis(grid=False, labelAngle=0)),
        y=alt.Y("값:Q", title=unit_label, scale=alt.Scale(zero=False, nice=True), axis=alt.Axis(format=",.0f")),
        color=color,
    )
    tip = [alt.Tooltip("그룹:N", title="구분"), alt.Tooltip("연도:O"), alt.Tooltip("값:Q", title=unit_label, format=",.1f")]
    lines = base.mark_line(strokeWidth=2, strokeJoin="round", strokeCap="round")
    dots = base.mark_circle(size=64, opacity=1, stroke=SURFACE, strokeWidth=2)
    hit = base.mark_circle(size=420, opacity=0).encode(tooltip=tip)  # 호버 영역을 크게
    return style(alt.layer(lines, dots, hit).properties(height=height))


def grouped_bar_chart(long_df: pd.DataFrame, unit_label: str, slots: dict, height=320):
    """여러 단지의 연도별 막대 (열: 연도, 단지, 값)."""
    names = list(slots.keys())
    scale = alt.Scale(domain=names, range=[slots[g] for g in names])
    ch = (
        alt.Chart(long_df)
        .mark_bar(size=14, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("연도:O", title=None, axis=alt.Axis(grid=False, ticks=False, labelAngle=0)),
            xOffset=alt.XOffset("단지:N", sort=names),
            y=alt.Y("값:Q", title=unit_label, axis=alt.Axis(format=",.0f")),
            color=alt.Color("단지:N", scale=scale, legend=alt.Legend(title=None)),
            tooltip=[alt.Tooltip("단지:N"), alt.Tooltip("연도:O"), alt.Tooltip("값:Q", title=unit_label, format=",.1f")],
        )
        .properties(height=height)
    )
    return style(ch)


def monthly_chart(long_df: pd.DataFrame, unit_label: str, slots: dict, height=320):
    """월별 추이 (열: 월(날짜), 단지, 값). 점이 많아 마우스를 올린 점만 표시."""
    names = list(slots.keys())
    scale = alt.Scale(domain=names, range=[slots[g] for g in names])
    hover = alt.selection_point(fields=["월", "단지"], on="mouseover", clear="mouseout", empty=False)
    base = alt.Chart(long_df).encode(
        x=alt.X("월:T", title=None, axis=alt.Axis(grid=False, format="%Y-%m", labelAngle=0, tickCount=8)),
        y=alt.Y("값:Q", title=unit_label, scale=alt.Scale(zero=False, nice=True), axis=alt.Axis(format=",.0f")),
        color=alt.Color("단지:N", scale=scale, legend=alt.Legend(title=None) if len(names) > 1 else None),
    )
    lines = base.mark_line(strokeWidth=2, strokeJoin="round", strokeCap="round")
    dots = (
        base.mark_circle(size=90, stroke=SURFACE, strokeWidth=2)
        .encode(
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[alt.Tooltip("단지:N"), alt.Tooltip("월:T", format="%Y-%m"),
                     alt.Tooltip("값:Q", title=unit_label, format=",.1f")],
        )
        .add_params(hover)
    )
    return style(alt.layer(lines, dots).properties(height=height))


def color_slots(selected: list, universe: list) -> dict:
    """색은 '대상(그룹)'을 따라간다.
    전체 그룹이 8개 이하이면 전체 목록 순서대로 고정(필터를 바꿔도 색이 안 바뀜),
    8개를 넘으면 선택한 순서대로 앞의 색부터 배정한다(색을 돌려쓰지 않음)."""
    if len(universe) <= len(SERIES):
        return {g: SERIES[universe.index(g)] for g in selected}
    return {g: SERIES[i] for i, g in enumerate(selected[: len(SERIES)])}
# charts-end

CSS = """
<style>
.block-container {padding-top: 4rem;}
h1 {padding-top: .4rem; line-height: 1.35 !important;}
.ct {font-size: 21px; font-weight: 700; color: inherit; margin: 2px 0 0 0;}
.cs {font-size: 14px; opacity: .7; margin: 2px 0 8px 0;}
.kpi-row {display: grid; grid-template-columns: 1.5fr 1fr 1fr 1fr; gap: 12px; margin: 6px 0 22px 0;}
.kpi {background: rgba(128,128,128,0.08); border: 1px solid rgba(128,128,128,0.25); border-radius: 12px; padding: 14px 18px;}
.kpi .lab {opacity: .7; font-size: 13px; margin-bottom: 2px;}
.kpi .val {color: inherit; font-size: 28px; font-weight: 600; line-height: 1.25;}
.kpi.hero .val {font-size: 48px; line-height: 1.15;}
.kpi .unit {opacity: .7; font-size: 14px; font-weight: 400; margin-left: 6px;}
.kpi .sub {opacity: .7; font-size: 12.5px; margin-top: 2px;}
.kpi.top {display: flex; align-items: center; gap: 28px; flex-wrap: wrap;}
.kpi.top .topyrs {display: flex; gap: 6px; margin-left: auto; flex-wrap: wrap; align-items: stretch;}
.kpi.top .yr {min-width: 84px; text-align: center; padding: 8px 12px; border-left: 1px solid rgba(128,128,128,.25);}
.kpi.top .yr.in {background: rgba(36,71,110,.10); border-radius: 8px; border-left-color: transparent;}
.kpi.top .yl {opacity: .7; font-size: 12.5px;}
.kpi.top .yv {font-size: 22px; font-weight: 600; line-height: 1.3;}
.kpi.top .yd {opacity: .7; font-size: 12px;}
@media (max-width: 900px) {.kpi-row {grid-template-columns: 1fr 1fr;}}
</style>
"""


def chart_title(title: str, sub: str = ""):
    t, sb = title.replace("~", "&#126;"), sub.replace("~", "&#126;")  # '~' 두 개가 취소선으로 해석되지 않도록
    st.markdown(f"<div class='ct'>{t}</div><div class='cs'>{sb}</div>", unsafe_allow_html=True)


def kpi_row(items: list, single: bool = False, cols: str = ""):
    """items: [(라벨, 값, 단위, 보조설명, hero 여부)]"""
    cells = []
    for lab, val, unit, sub, hero in items:
        u = f"<span class='unit'>{unit}</span>" if unit else ""
        cells.append(
            f"<div class='kpi{' hero' if hero else ''}'><div class='lab'>{lab}</div>"
            f"<div class='val'>{val}{u}</div><div class='sub'>{sub}</div></div>"
        )
    style_attr = " style='grid-template-columns:1fr;margin-bottom:12px'" if single else (
        f" style='grid-template-columns:{cols}'" if cols else "")
    st.markdown(CSS + f"<div class='kpi-row'{style_attr}>" + "".join(cells).replace("~", "&#126;") + "</div>",
                unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# BigQuery 로드
# ──────────────────────────────────────────────────────────────
@st.cache_resource
def get_client() -> bigquery.Client:
    try:
        if "gcp_service_account" in st.secrets:
            creds = service_account.Credentials.from_service_account_info(
                dict(st.secrets["gcp_service_account"])
            )
            return bigquery.Client(credentials=creds, project=PROJECT)
    except Exception:
        pass  # secrets.toml 이 없으면 기본 인증(ADC) 사용
    return bigquery.Client(project=PROJECT)


@st.cache_data(ttl=3600, show_spinner="평형 구성을 불러오는 중...")
def load_pyeong() -> pd.DataFrame:
    sql = f"""
    SELECT apartment_code,
      CASE WHEN pyeong IS NULL THEN '미등록'
           WHEN pyeong < 30 THEN '20평형'
           WHEN pyeong < 40 THEN '30평형'
           WHEN pyeong < 50 THEN '40평형'
           ELSE '50평형 이상' END AS band,
      COUNT(*) AS hh
    FROM `{DATASET}.pbi_ref_apt_unit_area`
    GROUP BY 1, 2
    """
    return get_client().query(sql).to_dataframe()


@st.cache_data(ttl=3600, show_spinner="BigQuery에서 사용량 데이터를 불러오는 중...")
def load_fact() -> pd.DataFrame:
    sql = f"""
    SELECT sales_ym, apartment_code, category, product_name,
           metered_row_cnt, usage_m3, usage_mj
    FROM `{DATASET}.pbi_fact_residential_apt`
    WHERE metered_row_cnt > 0 AND usage_m3 IS NOT NULL
    """
    df = get_client().query(sql).to_dataframe()
    df["sales_ym"] = pd.to_datetime(df["sales_ym"])
    df["product"] = df["category"].astype(str) + "/" + df["product_name"].astype(str)
    return df


@st.cache_data(ttl=3600, show_spinner="BigQuery에서 단지 정보를 불러오는 중...")
def load_master() -> pd.DataFrame:
    sql = f"""
    SELECT d.apartment_code, d.apartment_name, d.sigungu,
           b.built_year, a.avg_area, a.avg_py, a.units, i.households, i.address, i.lat, i.lon
    FROM `{DATASET}.pbi_dim_apartment` d
    LEFT JOIN (
        SELECT apartment_code, ANY_VALUE(built_year) AS built_year
        FROM `{DATASET}.pbi_ref_apt_built_year` GROUP BY 1
    ) b USING (apartment_code)
    LEFT JOIN (
        SELECT apartment_code, AVG(area_m2) AS avg_area, AVG(pyeong) AS avg_py, COUNT(*) AS units
        FROM `{DATASET}.pbi_ref_apt_unit_area`
        WHERE area_m2 IS NOT NULL OR pyeong IS NOT NULL GROUP BY 1
    ) a USING (apartment_code)
    LEFT JOIN (
        SELECT apartment_code, ANY_VALUE(households) AS households,
               ANY_VALUE(address) AS address, ANY_VALUE(lat) AS lat, ANY_VALUE(lon) AS lon
        FROM `{DATASET}.pbi_ref_apt_info` GROUP BY 1
    ) i USING (apartment_code)
    """
    m = get_client().query(sql).to_dataframe()
    m = m.drop_duplicates("apartment_code").reset_index(drop=True)
    m["built_year"] = pd.to_numeric(m["built_year"], errors="coerce")
    m["avg_area"] = pd.to_numeric(m["avg_area"], errors="coerce")
    m["avg_py"] = pd.to_numeric(m["avg_py"], errors="coerce")
    m["lat"] = pd.to_numeric(m["lat"], errors="coerce")
    m["lon"] = pd.to_numeric(m["lon"], errors="coerce")
    return m


def add_area_band(m: pd.DataFrame) -> pd.DataFrame:
    """면적대(공급평형 기준)는 캐시 밖에서 계산한다 (라벨을 바꿔도 캐시 때문에 옛 이름이 남지 않도록)."""
    m = m.copy()
    band = pd.cut(m["avg_py"], bins=AREA_BINS, labels=AREA_LABELS, right=False)
    m["area_band"] = band.astype(object).where(m["avg_py"].notna(), AREA_NONE)
    return m


# ──────────────────────────────────────────────────────────────
# 계산 함수
# ──────────────────────────────────────────────────────────────
def build_apt_period(fact: pd.DataFrame, val_col: str, per_month: bool) -> pd.DataFrame:
    """단지 × 기간(연도 / 최근12개월) 별 세대당 사용량.

    - 월별로 (선택한 상품들의) 사용량·계량기 수를 단지 단위로 합산
    - 기간 내 12개월이 모두 있는 단지만 사용 (신축·중도 개통 단지의 부분연도 왜곡 방지)
    - hh   = 월평균 계량기 수(≈ 세대수),  per_hh = 사용량 / hh
    """
    if fact.empty:
        return pd.DataFrame(columns=["apartment_code", "period", "usage", "hh", "per_hh"])

    m = fact.groupby(["apartment_code", "sales_ym"], as_index=False).agg(
        usage=(val_col, "sum"), cnt=("metered_row_cnt", "sum")
    )
    m["year"] = m["sales_ym"].dt.year

    def agg(frame: pd.DataFrame, period_col) -> pd.DataFrame:
        g = frame.groupby(["apartment_code", period_col], as_index=False).agg(
            usage=("usage", "sum"), cnt=("cnt", "sum"), n=("sales_ym", "nunique")
        )
        g = g[g["n"] >= 12].copy()
        g["hh"] = g["cnt"] / g["n"]
        g = g.rename(columns={period_col: "period"})
        return g[["apartment_code", "period", "usage", "hh"]]

    cal = agg(m, "year")
    cal["period"] = cal["period"].astype(int).astype(str)

    last = m["sales_ym"].max()
    start = last - pd.DateOffset(months=11)
    ttm_frame = m[m["sales_ym"] >= start].copy()
    ttm_frame["p"] = TTM
    ttm = agg(ttm_frame, "p")

    out = pd.concat([cal, ttm], ignore_index=True)
    if per_month:
        out["usage"] = out["usage"] / 12
    out["per_hh"] = out["usage"] / out["hh"]
    return out


def group_period_table(ap: pd.DataFrame, group_col: str, how: str) -> pd.DataFrame:
    keys = [group_col, "period"]
    if how == W_AVG:
        g = ap.groupby(keys).agg(u=("usage", "sum"), h=("hh", "sum"))
        s = g["u"] / g["h"]
    elif how == S_AVG:
        s = ap.groupby(keys)["per_hh"].mean()
    else:
        s = ap.groupby(keys)["per_hh"].median()
    return s.unstack("period")


def recent_pooled(ap_df: pd.DataFrame, group_col: str, how: str, recent: list) -> pd.Series:
    """최근 N개년 평균. 세대수 가중평균이면 연도별 평균을 다시 평균하지 않고
    (N개년 사용량 합) ÷ (N개년 세대수 합)으로 계산한다. 그 외(단순평균·중앙값)는 연도별 값의 평균."""
    if how == W_AVG:
        g = ap_df[ap_df["period"].isin(recent)].groupby(group_col).agg(u=("usage", "sum"), h=("hh", "sum"))
        return g["u"] / g["h"]
    return group_period_table(ap_df, group_col, how)[recent].mean(axis=1)


def calendar_cols(cols) -> list:
    return sorted(c for c in cols if str(c).isdigit())


def sort_labels(labels, order=None):
    if order:
        rank = {l: i for i, l in enumerate(order)}
        return sorted(labels, key=lambda x: (rank.get(x, 999), str(x)))
    return sorted(labels, key=lambda x: (x == BUILT_NONE, str(x)))


AGE_FILTERS = {  # 준공 후 경과년수 = 기준연도 − 준공연도
    "전체": None,
    "5년 이하": (0, 5),
    "10년 이하 (신축)": (0, 10),
    "20년 이하": (0, 20),
    "10년 초과 (구축)": (11, 200),
    "20년 초과 (노후)": (21, 200),
    "30년 초과": (31, 200),
}
AGE_GROUPS = ["5년 이하 · 신축", "6~10년 · 신축", "11~20년 · 구축", "21~30년 · 구축", "30년 초과 · 구축"]


def make_age_group(year: pd.Series, ref_year: int) -> pd.Series:
    out = pd.Series(BUILT_NONE, index=year.index, dtype=object)
    ok = year.notna()
    age = ref_year - year[ok].astype(int)
    out[ok] = pd.cut(age, bins=[-1000, 5, 10, 20, 30, 1000], labels=AGE_GROUPS).astype(object)
    return out


def make_built_group(year: pd.Series, mode: str) -> pd.Series:
    out = pd.Series(BUILT_NONE, index=year.index, dtype=object)
    ok = year.notna()
    y = year[ok].astype(int)
    if mode == "연도별":
        out[ok] = y.astype(str) + "년"
    else:
        step = 10 if mode.startswith("10") else 5
        s = (y // step) * step
        out[ok] = s.astype(str) + "~" + (s + step - 1).astype(str)
    return out


def summarize(ap: pd.DataFrame, group_col: str, how: str, n_recent: int, order=None):
    """그룹별 연도 표 + 최근 N개년 평균 + 3개년 이동평균."""
    tbl = group_period_table(ap, group_col, how)
    cal = calendar_cols(tbl.columns)
    if not cal:
        return None
    recent = cal[-n_recent:]
    roll = tbl[cal].T.rolling(3, min_periods=3).mean().T

    meta = (
        ap[ap["period"] == cal[-1]]
        .groupby(group_col)
        .agg(단지수=("apartment_code", "nunique"), 세대수=("hh", "sum"))
    )
    out = tbl[cal + ([TTM] if TTM in tbl.columns else [])].copy()
    out[f"최근{len(recent)}개년 평균({recent[0]}~{recent[-1]})"] = recent_pooled(ap, group_col, how, recent).reindex(tbl.index)
    out[f"3개년 이동평균({cal[-1]})"] = roll[cal[-1]] if len(cal) >= 3 else np.nan
    out = out.join(meta)
    out = out.reindex(sort_labels(out.index, order))
    return out, roll, cal


def show_df(data, **kw):
    """Streamlit 버전에 따라 width 인자가 다르므로 호환 처리."""
    try:
        st.dataframe(data, width="stretch", **kw)
    except TypeError:
        st.dataframe(data, use_container_width=True, **kw)


def show_alt(chart):
    try:
        st.altair_chart(chart, theme=None, width="stretch")
    except TypeError:
        st.altair_chart(chart, theme=None, use_container_width=True)


def fmt_table(df: pd.DataFrame):
    count_cols = [c for c in ["단지수", "세대수"] if c in df.columns]
    sty = df.style.format("{:,.1f}", na_rep="-")
    if count_cols:
        sty = sty.format("{:,.0f}", na_rep="-", subset=count_cols)
    return sty


def to_long(wide: pd.DataFrame, value_cols: list, groups: list) -> pd.DataFrame:
    """행=그룹, 열=연도 표를 (연도, 그룹, 값) 세로 형태로."""
    w = wide.loc[groups, value_cols].copy()
    w.index.name = "그룹"
    long = w.reset_index().melt(id_vars="그룹", var_name="연도", value_name="값").dropna()
    long["연도"] = long["연도"].astype(str)
    return long


# ──────────────────────────────────────────────────────────────
# 화면 공통 컴포넌트
# ──────────────────────────────────────────────────────────────
def render_matrix(ap, how, n_recent, unit_label):
    """가로=구·군, 세로=면적대 매트릭스. 색이 진할수록 세대당 사용량이 많음. ★=그 면적대에서 가장 많이 쓰는 구·군."""
    d = ap[(ap["area_band"] != AREA_NONE) & ap["sigungu"].notna()]
    if d.empty:
        return
    d = d.assign(_k=d["area_band"].astype(str) + "||" + d["sigungu"].astype(str))
    res = summarize(d, "_k", how, n_recent)
    if res is None:
        return
    tbl = res[0]
    avg_col = [c for c in tbl.columns if c.startswith("최근") and "개년 평균" in c][0]
    mx = tbl[[avg_col, "단지수"]].dropna(subset=[avg_col]).reset_index()
    mx.columns = ["k", "값", "단지수"]
    mx["면적대"] = mx["k"].str.split("||", regex=False).str[0]
    mx["구·군"] = mx["k"].str.split("||", regex=False).str[1]
    if mx.empty:
        return
    chart_title("구·군 × 면적대 매트릭스", f"{unit_label} · 최근 {n_recent}개년 평균 · 진할수록 사용량 많음 · ★ = 해당 면적대 1위 구·군")
    mode = st.radio("색상 비교 기준", ["면적대(가로줄) 안에서 비교", "전체 값 기준"], horizontal=True, key="mx_mode")
    if mode.startswith("면적대"):
        g = mx.groupby("면적대")["값"]
        lo, hi = g.transform("min"), g.transform("max")
        mx["t"] = ((mx["값"] - lo) / (hi - lo)).where(hi > lo, 0.5)
    else:
        lo, hi = mx["값"].min(), mx["값"].max()
        mx["t"] = ((mx["값"] - lo) / (hi - lo)) if hi > lo else 0.5
    rowmean = mx.groupby("면적대")["값"].transform("mean")
    mx["행 평균 대비"] = (mx["값"] / rowmean - 1) * 100
    mx["top"] = mx["값"] == mx.groupby("면적대")["값"].transform("max")
    mx["표시"] = mx["값"].map(lambda v: f"{v:,.0f}") + mx["top"].map({True: " ★", False: ""})
    mx["표본"] = np.where(mx["단지수"] < 3, 0.55, 1.0)
    gu_order = list(mx.groupby("구·군")["값"].mean().sort_values(ascending=False).index)
    row_order = [a for a in AREA_LABELS if a in set(mx["면적대"])]
    base = alt.Chart(mx).encode(
        x=alt.X("구·군:N", sort=gu_order, title=None, axis=alt.Axis(orient="top", labelAngle=0, ticks=False, labelFontSize=12)),
        y=alt.Y("면적대:N", sort=row_order, title=None,
                axis=alt.Axis(ticks=False, labelLimit=240, labelFontSize=12,
                              labelExpr="split(replace(datum.label, ' (', '|('), '|')")),
    )
    rect = base.mark_rect(stroke="white", strokeWidth=2, cornerRadius=3).encode(
        color=alt.Color("t:Q", legend=None, scale=alt.Scale(
            domain=[0, 0.25, 0.5, 0.75, 1], range=["#f4f8fc", "#cfe0f1", "#8fb8de", "#4a82bd", "#1b3f6e"])),
        opacity=alt.Opacity("표본:Q", scale=None),
        tooltip=[alt.Tooltip("면적대:N"), alt.Tooltip("구·군:N"),
                 alt.Tooltip("값:Q", title=unit_label, format=",.0f"),
                 alt.Tooltip("단지수:Q", title="단지 수", format=",.0f"),
                 alt.Tooltip("행 평균 대비:Q", title="면적대 평균 대비(%)", format="+.1f")],
    )
    text = base.mark_text(font=FONT, fontSize=13, fontWeight="bold").encode(
        text="표시:N",
        color=alt.condition(alt.datum.t > 0.62, alt.value("white"), alt.value("#1f2d3d")),
    )
    best = base.transform_filter(alt.datum.top).mark_rect(
        fill=None, stroke="#0f2340", strokeWidth=2, cornerRadius=3)
    h = max(180, 62 * len(row_order) + 40)
    show_alt(style(alt.layer(rect, best, text).properties(height=h)))
    st.caption("흐린 칸 = 단지 3개 미만(표본 적음). 칸 위에 마우스를 올리면 단지 수와 면적대 평균 대비 %가 보입니다.")


def render_group_tab(ap, group_col, how, n_recent, unit_label, order=None, key="",
                     sort_by_value=False, overall=None, extra=None):
    res = summarize(ap, group_col, how, n_recent, order)
    if res is None:
        st.warning("12개월이 모두 채워진 연도 데이터가 없습니다. 필터를 확인하세요.")
        return
    tbl, roll, cal = res
    avg_col = [c for c in tbl.columns if c.startswith("최근") and "개년 평균" in c][0]

    left, right = st.columns([1, 1], gap="large")
    with left:
        bar_df = tbl[[avg_col]].dropna().reset_index()
        bar_df.columns = ["그룹", "값"]
        if sort_by_value:
            bar_df = bar_df.sort_values("값", ascending=False)
        sub = unit_label + (f" · 회색 선 = 전체 평균 {overall:,.1f}" if overall is not None else "")
        chart_title(avg_col, sub)
        show_alt(bar_chart(bar_df, unit_label, ref=overall))
    with right:
        groups_all = list(tbl.index)
        default = groups_all if len(groups_all) <= len(SERIES) else groups_all[:5]
        chart_title("연도별 추이", unit_label)
        picked = st.multiselect(
            "표시할 그룹 (최대 8개)", groups_all, default=default, max_selections=len(SERIES),
            key=f"trend_{key}_{abs(hash(tuple(groups_all))) % 10**8}",
        )
        if picked:
            slots = color_slots(picked, groups_all)
            show_alt(line_chart(to_long(tbl, cal, picked), unit_label, slots))
        else:
            st.info("표시할 그룹을 선택하세요.")

    if extra is not None:
        extra()

    st.markdown("**연도별 값 / 최근 평균 / 3개년 이동평균**")
    show_df(fmt_table(tbl))

    with st.expander("3개년 이동평균 추이 (각 연도 기준 직전 3년 평균)"):
        roll_cols = [c for c in cal if roll[c].notna().any()]
        if roll_cols and picked:
            slots = color_slots(picked, groups_all)
            show_alt(line_chart(to_long(roll, roll_cols, picked), unit_label, slots))
        show_df(roll.style.format("{:,.1f}", na_rep="-"))

    csv = tbl.to_csv().encode("utf-8-sig")
    st.download_button("표 CSV 다운로드", csv, file_name=f"{group_col}_summary.csv", key=f"dl_{key}")


# ──────────────────────────────────────────────────────────────
# 메인
# ──────────────────────────────────────────────────────────────
st.markdown(CSS, unsafe_allow_html=True)  # 제목 위쪽 여백이 먼저 적용되도록
st.title("🔥 공동주택 세대당 가스 사용량")

try:
    fact_all = load_fact()
    master = add_area_band(load_master())
except Exception as e:  # 인증/권한 오류를 화면에 표시
    st.error(f"BigQuery 로드 실패: {e}")
    st.stop()

# ── 사이드바 ─────────────────────────────────────────────────
with st.sidebar:
    st.header("조건")
    unit = st.radio("사용량 단위", ["m³", "MJ"], horizontal=True)
    basis = st.radio("표시 기준", ["연간 세대당", "월평균 세대당"], horizontal=True)
    how = st.radio("그룹 평균 방식", [W_AVG, S_AVG, S_MED])
    n_recent = st.slider("‘최근 N개년 평균’의 N", 2, 5, 3)

    usages = [u for u in ["개별난방용", "취사난방용", "취사용", "중앙난방용"]
              if u in set(fact_all["product_name"])]
    usages += sorted(set(fact_all["product_name"]) - set(usages))
    sel_usages = st.multiselect(
        "용도", usages, default=[u for u in ["개별난방용", "취사난방용"] if u in usages],
        help="개별난방용·취사난방용: 세대별 난방 포함. 취사용은 난방이 없어 사용량이 훨씬 작고, "
             "중앙난방용은 단지 단위 계량이라 세대당 값이 크게 달라 기본에서 제외했습니다.",
    )
    cats = sorted(fact_all["category"].dropna().unique())
    sel_cats = st.multiselect(
        "요금 구분", cats, default=[c for c in ["가스요금"] if c in cats],
        help="가스요금: 일반 요금 적용분 / 우선사용: 우선사용 적용분",
    )
    sel_products = [p for p in fact_all["product"].unique()
                    if p.split("/", 1)[-1] in sel_usages and p.split("/", 1)[0] in sel_cats]
    st.divider()
    st.subheader("세부 조건")
    st.caption("여러 조건을 함께 고르면 모두 만족하는 단지만 집계합니다. (예: 수성구 · 준공 최근 10년 · 85㎡ 이상)")
    sigungus = sorted(master["sigungu"].dropna().unique())
    sel_sigungu = st.multiselect("구·군 (비우면 전체)", sigungus)

    BY_MIN = 1980
    BY_MAX = max(pd.Timestamp.today().year, int(pd.to_numeric(master["built_year"], errors="coerce").max() or 0))
    by_lo, by_hi = st.slider(
        "준공연도 (바를 좌우로 조정)", BY_MIN, BY_MAX, (BY_MIN, BY_MAX), step=1,
        help="기본(1980~현재 전체)에서는 준공연도를 모르는 단지와 1980년 이전 단지까지 모두 포함합니다. "
             "바를 움직이면 그 범위에 준공된 단지만 집계합니다.",
    )
    if (by_lo, by_hi) == (BY_MIN, BY_MAX):
        by_lo, by_hi = None, None

    REF_YEAR = int(fact_all["sales_ym"].max().year)
    age_pick = st.selectbox(
        "신축 / 구축 (준공 후 경과년수)", list(AGE_FILTERS.keys()),
        help=f"경과년수 = {REF_YEAR}년(데이터 최종 연도) − 준공연도. 신축 = 10년 이하, 구축 = 10년 초과. "
             "준공연도를 모르는 단지는 이 조건을 고르면 제외됩니다. 위 준공연도 바와 함께 적용됩니다.",
    )

    area_opts = AREA_LABELS + [AREA_NONE]
    sel_areas = st.multiselect(
        "면적대 (공급평형 기준)", area_opts,
        help="단지 내 세대별 ‘공급평형’의 평균으로 단지를 분류합니다 (공급면적 ≈ 평형×3.3㎡). "
             "비우면 전체. 전용면적은 단지 정보 박스의 ‘전용면적별 세대수’에서 확인하세요.",
    )
    st.caption("면적대는 공급평형(공급면적≈평형×3.3㎡) 기준 · 전용면적은 단지 정보에 표시")

    hh_vals = pd.to_numeric(master["households"], errors="coerce").dropna()
    hh_cap = int(min(3000, max(500, (hh_vals.max() // 100) * 100))) if len(hh_vals) else 2000
    min_hh = st.slider("세대기준 (이상)", 0, hh_cap, 0, step=100, format="%d세대 이상",
                       help="단지 세대수가 이 값 이상인 단지만 집계합니다. 0이면 전체 "
                            "(세대수 정보가 없는 단지는 0일 때만 포함).")
    st.divider()

    st.caption(
        "연간 값은 해당 연도 12개월이 모두 있는 단지만 계산합니다. "
        "‘최근12개월’은 데이터의 마지막 월까지의 12개월입니다."
    )
    if st.button("데이터 새로고침"):
        st.cache_data.clear()
        st.rerun()

if not sel_products:
    st.info("사이드바에서 용도와 요금 구분을 하나 이상 선택하세요.")
    st.stop()

val_col = "usage_m3" if unit == "m³" else "usage_mj"
per_month = basis.startswith("월평균")
unit_label = f"{unit}/세대/{'월' if per_month else '년'}"

fact = fact_all[fact_all["product"].isin(sel_products)]
ap_all = build_apt_period(fact, val_col, per_month)
ap_all = ap_all.merge(master, on="apartment_code", how="inner")
ap_base = ap_all  # 세부 조건(구·군/면적/연식/세대) 적용 전 전체 단지 — 유사단지 찾기에서 사용
if min_hh > 0:
    ap_all = ap_all[pd.to_numeric(ap_all["households"], errors="coerce") >= min_hh]
if by_lo is not None:
    _by = pd.to_numeric(ap_all["built_year"], errors="coerce")
    ap_all = ap_all[(_by >= by_lo) & (_by <= by_hi)]
if AGE_FILTERS[age_pick] is not None:
    _age = REF_YEAR - pd.to_numeric(ap_all["built_year"], errors="coerce")
    _lo, _hi = AGE_FILTERS[age_pick]
    ap_all = ap_all[(_age >= _lo) & (_age <= _hi)]
if sel_areas:
    ap_all = ap_all[ap_all["area_band"].isin(sel_areas)]
ap = ap_all[ap_all["sigungu"].isin(sel_sigungu)] if sel_sigungu else ap_all

if ap.empty:
    st.warning("조건에 맞는 데이터가 없습니다. 세부 조건(구·군, 준공 시기, 신축/구축, 면적대, 세대기준)을 확인하세요.")
    st.stop()

# ── 요약 카드 ────────────────────────────────────────────────
last_month = fact_all["sales_ym"].max().strftime("%Y-%m")
ov_tbl = group_period_table(ap.assign(_all="전체"), "_all", how)
ov_cal = calendar_cols(ov_tbl.columns)
overall_recent = None
if ov_cal:
    rec = ov_cal[-n_recent:]
    overall_recent = float(recent_pooled(ap.assign(_all="전체"), "_all", how, rec)["전체"])
    latest = ov_cal[-1]
    latest_ap = ap[ap["period"] == latest]
    delta_txt, delta_sub = "-", "비교할 전년 데이터 없음"
    if len(ov_cal) >= 2:
        prev = ov_cal[-2]
        pct = (ov_tbl.loc["전체", latest] / ov_tbl.loc["전체", prev] - 1) * 100
        delta_txt = f"{'▲' if pct >= 0 else '▼'} {abs(pct):.1f}%"
        delta_sub = f"{prev}년 → {latest}년"
    # 최상단 박스: 최근 N개년 평균(왼쪽) + 연도별 평균값(오른쪽)
    yrs_html = ""
    cols_show = ov_cal + ([TTM] if TTM in ov_tbl.columns else [])
    for k, c in enumerate(cols_show):
        v = ov_tbl.loc["전체", c]
        if pd.isna(v):
            continue
        d = ""
        if c in ov_cal and ov_cal.index(c) > 0:
            pv_ = ov_tbl.loc["전체", ov_cal[ov_cal.index(c) - 1]]
            if pd.notna(pv_) and pv_:
                pc = (v / pv_ - 1) * 100
                d = f"{'▲' if pc >= 0 else '▼'} {abs(pc):.1f}%"
        lab = f"{c}년" if c in ov_cal else "최근 12개월"
        yrs_html += (f"<div class='yr{' in' if c in rec else ''}'><div class='yl'>{lab}</div>"
                     f"<div class='yv'>{v:,.0f}</div><div class='yd'>{d or '&nbsp;'}</div></div>")
    how_note = (f"{len(rec)}개년 사용량 합 ÷ {len(rec)}개년 세대수 합" if how == W_AVG else "연도별 값의 평균")
    st.markdown(
        CSS + "<div class='kpi top' style='margin:6px 0 12px 0'><div>"
        f"<div class='lab'>전체 세대당 사용량 · 최근 {len(rec)}개년 평균 ({rec[0]}&#126;{rec[-1]})</div>"
        f"<div class='val' style='font-size:48px;line-height:1.15'>{overall_recent:,.0f}"
        f"<span class='unit'>{unit_label}</span></div>"
        f"<div class='sub'>{how} · {how_note} · 12개월이 채워진 연도 기준</div></div>"
        f"<div class='topyrs'>{yrs_html}</div></div>"
        f"<div style='font-size:12px;opacity:.6;margin:-4px 2px 10px'>오른쪽 = 연도별 평균값 ({unit_label}, 연한 파랑 칸은 위 평균에 포함된 연도, % = 전년 대비)</div>",
        unsafe_allow_html=True)
    # 신규 입주 단지 평균: 최근 N개년 창(rec) 안에서, 입주연도+2년 1월 이후 연도의 사용량만 사용
    r0 = ap[ap["period"].isin(rec)].copy()
    r0["_by"] = pd.to_numeric(r0["built_year"], errors="coerce")
    r0["_y"] = r0["period"].astype(int)
    new_lo, new_hi = int(rec[0]) - 2, int(rec[-1]) - 2
    elig = r0[r0["_by"].notna() & (r0["_by"] >= new_lo) & (r0["_by"] <= new_hi) & (r0["_y"] >= r0["_by"] + 2)]
    if elig.empty:
        new_val, new_sub = "-", f"{new_lo}~{new_hi}년 입주 단지 중 해당 데이터 없음"
        new_tbl = None
    else:
        nv = float(recent_pooled(elig.assign(_g="신규"), "_g", W_AVG, rec)["신규"])
        new_val = f"{nv:,.0f}"
        n_apt = elig["apartment_code"].nunique()
        gap = f" · 전체 평균 대비 {(nv / overall_recent - 1) * 100:+.1f}%" if overall_recent else ""
        new_sub = f"{new_lo}~{new_hi}년 입주 · 입주+2년째부터 · {n_apt:,}개 단지{gap}"
        elig = elig.assign(_g=elig["_by"].astype(int))
        new_tbl = pd.DataFrame({
            "사용량(" + unit_label + ")": recent_pooled(elig, "_g", W_AVG, rec),
            "단지 수": elig.groupby("_g")["apartment_code"].nunique(),
            "사용 연도": elig.groupby("_g")["_y"].agg(lambda v: f"{v.min()}~{v.max()}"),
            "세대수(합)": elig.groupby(["_g", "apartment_code"])["hh"].mean().groupby("_g").sum(),
        })
        new_tbl.index = [f"{i}년 입주" for i in new_tbl.index]
    kpi_row([
        (f"신규 입주 단지 평균 · 최근 {len(rec)}Y 입주", new_val, unit_label if new_val != "-" else "", new_sub, False),
        ("직전 연도 대비 증감", delta_txt, "", delta_sub, False),
        (f"분석 단지 ({latest}년 기준)", f"{latest_ap['apartment_code'].nunique():,}", "개",
         f"세대수 {latest_ap['hh'].sum():,.0f}", False),
        ("데이터 최종 월", last_month, "", f"‘{TTM}’은 이 달까지 12개월", False),
    ], cols="1.4fr 1fr 1fr 1fr")
    if new_tbl is not None:
        with st.expander("신규 입주 단지 평균 — 계산 기준과 입주연도별 상세"):
            st.markdown(
                f"- **대상**: {new_lo}\\~{new_hi}년에 입주(준공)한 단지 (최근 {len(rec)}개년 = {rec[0]}\\~{rec[-1]}년 창 기준)\n"
                f"- **사용 데이터**: 입주연도 + 2년째 1월부터. 예) 2023년 5월 입주 → 2025년 1\\~12월 사용량부터 사용 "
                f"(입주 후 최소 1년을 건너뛰고 안정화된 사용량만 반영)\n"
                f"- **계산**: 해당 단지·연도의 사용량 합 ÷ 세대수 합 (단지·연도가 늘어날수록 세대수가 큰 곳이 더 반영)\n"
                f"- 입주연도는 준공연도 자료를 사용합니다. 왼쪽 세부 조건(구·군, 면적대 등)을 바꾸면 그 조건 안에서 다시 계산합니다.")
            tb_ = new_tbl.copy()
            tb_["전체 평균 대비(%)"] = (tb_.iloc[:, 0] / overall_recent - 1) * 100 if overall_recent else np.nan
            show_df(tb_.style.format({tb_.columns[0]: "{:,.0f}", "단지 수": "{:,.0f}", "세대수(합)": "{:,.0f}",
                                      "전체 평균 대비(%)": "{:+.1f}"}))

    # 분석 단지 전체 목록 (다운로드)
    lst_codes = latest_ap["apartment_code"].unique()
    pv_all = ap[ap["apartment_code"].isin(lst_codes)].pivot_table(
        index="apartment_code", columns="period", values="per_hh", aggfunc="first")
    cal_cols = [c for c in ov_cal if c in pv_all.columns]
    out = pv_all[cal_cols + ([TTM] if TTM in pv_all.columns else [])].copy()
    out.columns = [f"{c}년 {unit_label}" if c in cal_cols else f"{TTM} {unit_label}" for c in out.columns]
    out[f"최근{len(rec)}개년 평균({rec[0]}~{rec[-1]})"] = recent_pooled(
        ap[ap["apartment_code"].isin(lst_codes)], "apartment_code", W_AVG, rec).reindex(pv_all.index)
    base = master[master["apartment_code"].isin(lst_codes)].set_index("apartment_code")[
        ["apartment_name", "sigungu", "address", "built_year", "households", "avg_area", "area_band"]
    ].rename(columns={"apartment_name": "단지명", "sigungu": "구·군", "address": "주소", "built_year": "준공연도",
                      "households": "세대수(정보)", "avg_area": "평균 전용면적(㎡)", "area_band": "면적대(공급평형)"})
    hh_last = latest_ap.set_index("apartment_code")["hh"].rename(f"{latest}년 검침 세대수(평균)")
    listing = base.join(hh_last).join(out).reset_index().rename(columns={"apartment_code": "단지코드"})
    listing = listing.sort_values(["구·군", "단지명"]).reset_index(drop=True)
    cnt_cols = [c for c in listing.columns if "세대수" in c]
    usage_cols = [c for c in listing.columns if "m³" in c or "MJ" in c or "평균(" in c]
    for c in cnt_cols + usage_cols:
        listing[c] = pd.to_numeric(listing[c], errors="coerce").round(0).astype("Int64")
    d1, d2 = st.columns([1, 3])
    with d1:
        st.download_button(
            f"⬇ 분석 단지 {len(listing):,}개 목록 (CSV)",
            listing.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"분석단지목록_{last_month}.csv", mime="text/csv",
        )
    with d2:
        with st.expander(f"분석 단지 {len(listing):,}개 목록 미리보기"):
            fm = {c: "{:,.0f}" for c in cnt_cols + usage_cols}
            fm["평균 전용면적(㎡)"] = "{:,.1f}"
            fm["준공연도"] = "{:.0f}"
            show_df(listing.style.format(fm, na_rep="-"), hide_index=True)
else:
    st.markdown(CSS, unsafe_allow_html=True)
    st.warning("12개월이 모두 채워진 연도 데이터가 없습니다.")



PY_BANDS = ["20평형", "30평형", "40평형", "50평형 이상"]


def py_band(p):
    if pd.isna(p):
        return "미등록"
    return "20평형" if p < 30 else "30평형" if p < 40 else "40평형" if p < 50 else "50평형 이상"


@st.cache_data(ttl=3600, show_spinner="전용면적 구성을 불러오는 중...")
def load_units() -> pd.DataFrame:
    sql = f"""
    SELECT apartment_code, pyeong, ROUND(area_m2) AS area, COUNT(*) AS hh
    FROM `{DATASET}.pbi_ref_apt_unit_area`
    GROUP BY 1, 2, 3
    """
    d = get_client().query(sql).to_dataframe()
    d["pyeong"] = pd.to_numeric(d["pyeong"], errors="coerce")
    d["area"] = pd.to_numeric(d["area"], errors="coerce")
    d["hh"] = pd.to_numeric(d["hh"], errors="coerce").fillna(0).astype(int)
    d["band"] = d["pyeong"].map(py_band)
    return d


def load_units_safe() -> pd.DataFrame:
    try:
        return load_units()
    except Exception:
        return pd.DataFrame(columns=["apartment_code", "pyeong", "area", "hh", "band"])


def area_text(code, units: pd.DataFrame) -> str:
    """전용·공급면적별 세대수 문자열. 예) 전용 84㎡ · 공급 33평형(109㎡) 828세대"""
    u = units[units["apartment_code"] == code]
    if u.empty:
        return "면적 미등록"
    g = u.groupby(["area", "pyeong"], dropna=False)["hh"].sum().reset_index().sort_values("area")
    parts = []
    for r in g.itertuples():
        a = f"전용 {r.area:.0f}㎡" if pd.notna(r.area) else "전용면적 미등록"
        p = f" · 공급 {int(r.pyeong)}평형({r.pyeong * 3.3:.0f}㎡)" if pd.notna(r.pyeong) else ""
        parts.append(f"{a}{p} {int(r.hh):,}세대")
    return " · ".join(parts)


def _agg_how(vals: pd.Series, w: pd.Series) -> float:
    if len(vals) == 0:
        return np.nan
    if how == S_MED:
        return float(vals.median())
    if how == S_AVG or w.sum() <= 0:
        return float(vals.mean())
    return float(np.average(vals, weights=w))


GU_COLOR = "#2f9e8f"
GU_TEXT = "#1f7569"
GU_LINE = {"20평형": "#7fc9bd", "30평형": "#3fa595", "40평형": "#2f8a7d", "50평형 이상": "#256f65"}
APT_COLOR = "#24476e"   # 이 단지 전체(실측): 짙은 네이비
LINE_COLORS = {"20평형": "#ecc99a", "30평형": "#e8ad88", "40평형": "#d9967c", "50평형 이상": "#bf8372"}
LINE_TEXT = {"20평형": "#a97a2f", "30평형": "#b35f2c", "40평형": "#92462a", "50평형 이상": "#6e3322"}
BAND_COLORS = {"20평형": "#e6b66b", "30평형": "#d9824a", "40평형": "#b4533a", "50평형 이상": "#7f3b2a"}


def pyeong_ctx(ns: str = ""):
    """평형별 참고값 계산에 필요한 자료 (단일 평형 단지 목록 + 비교 범위 선택)."""
    units = load_units_safe()
    c_ref, c_gu = st.columns(2)
    with c_ref:
        ref = st.checkbox("이 단지의 평형별 추정 평균 보기", value=True, key=f"py_ref{ns}",
                          help="이 단지 안의 평형별 사용량은 실측값이 없어, 한 평형으로만 구성된 다른 단지들의 평형별 상대 사용량으로 "
                               "추정합니다. 끄면 단지 전체 실측값만 보여줍니다.")
    with c_gu:
        try:
            gu_on = st.toggle("같은 구·군 평균도 함께 보기", value=False, key=f"py_gu{ns}",
                              help="켜면 이 단지가 속한 구·군의 평균(전체·평형별)을 연한 회색 막대로 오른쪽에 추가합니다.")
        except AttributeError:
            gu_on = st.checkbox("같은 구·군 평균도 함께 보기", value=False, key=f"py_gu{ns}")
    comp = units[units["band"].isin(PY_BANDS)].groupby(["apartment_code", "band"])["hh"].sum().unstack(fill_value=0)
    if comp.empty or not ref:
        return {"units": units, "single": pd.DataFrame(columns=["band", "share", "sigungu"]), "scope": "", "ref": False, "gu": gu_on}
    tot_all = units.groupby("apartment_code")["hh"].sum()
    single = pd.DataFrame({"band": comp.idxmax(axis=1), "share": comp.max(axis=1) / tot_all.reindex(comp.index)})
    single = single[single["share"] >= 0.9].join(master.set_index("apartment_code")["sigungu"])
    return {"units": units, "single": single, "scope": "전체", "ref": True, "gu": gu_on}


def _pool(code, ctx):
    pool = ctx["single"][ctx["single"].index != code]
    if ctx["scope"].startswith("같은"):
        gu = master.set_index("apartment_code")["sigungu"].get(code)
        pool = pool[pool["sigungu"] == gu]
    return pool


def _apt_bands(code, ctx):
    u = ctx["units"]
    u = u[u["apartment_code"] == code]
    comp_c = u[u["band"].isin(PY_BANDS)].groupby("band")["hh"].sum().reindex(PY_BANDS).fillna(0).astype(int)
    return comp_c[comp_c > 0], int(u["hh"].sum())


def est_split(total, comp_c, bench):
    """단지 전체 평균(total)을 평형별 상대 사용량(bench)에 비례해 나눈 추정치.

    추정값_b = total × bench_b ÷ (Σ n_b·bench_b ÷ Σ n_b)   → 세대수 가중평균이 실제 total과 정확히 일치.
    평형이 2개 미만이거나 비교값이 없는 평형이 있으면 None.
    """
    if len(comp_c) < 2 or pd.isna(total):
        return None
    if any(pd.isna(bench.get(b)) for b in comp_c.index):
        return None
    denom = sum(comp_c[b] * bench[b] for b in comp_c.index) / comp_c.sum()
    if not denom:
        return None
    return {b: float(total * bench[b] / denom) for b in comp_c.index}


_DL: dict = {}  # 다운로드용: 단지코드 → (차트 데이터, 기준선, 최근 N개년)


def year_pyeong_chart(code, ctx, cal):
    """연도별: 이 단지 전체(파랑) + 오른쪽에 이 단지의 평형별 추정 평균(주황 계열) + 전체 단지 평균 점선."""
    comp_c, total_hh = _apt_bands(code, ctx)
    pool = _pool(code, ctx) if ctx.get("ref") else None
    own = ap[ap["apartment_code"] == code].set_index("period")["per_hh"]
    rows = []
    for y in cal:
        if y not in own.index or pd.isna(own[y]):
            continue
        rows.append({"연도": f"{y}년", "구분": "이 단지 전체", "값": float(own[y]), "설명": f"{total_hh:,}세대 전체 (실측)"})
        if pool is not None:
            bench = {}
            for b in comp_c.index:
                cb = pool.index[pool["band"] == b]
                sub = ap[(ap["period"] == y) & ap["apartment_code"].isin(cb)]
                bench[b] = _agg_how(sub["per_hh"], sub["hh"]) if len(sub) >= 3 else np.nan
            est = est_split(float(own[y]), comp_c, bench)
            if est:
                for b, v in est.items():
                    rows.append({"연도": f"{y}년", "구분": f"{b} 추정", "값": v,
                                 "설명": f"이 단지 {b} {int(comp_c[b]):,}세대의 추정 평균 (실측 아님)"})
    gname = master.set_index("apartment_code")["sigungu"].get(code)
    gu_kinds = []
    if ctx.get("gu") and pd.notna(gname):
        gser = master.set_index("apartment_code")["sigungu"]
        gcodes = gser.index[gser == gname]
        sgu = ctx["single"][ctx["single"]["sigungu"] == gname] if pool is not None else None
        for y in cal:
            sub = ap[(ap["period"] == y) & ap["apartment_code"].isin(gcodes)]
            if len(sub):
                rows.append({"연도": f"{y}년", "구분": f"{gname} 전체 평균", "값": _agg_how(sub["per_hh"], sub["hh"]),
                             "설명": f"{gname} {len(sub)}개 단지 평균"})
            if sgu is not None:
                for b in comp_c.index:
                    cb = sgu.index[(sgu["band"] == b) & (sgu.index != code)]
                    sub = ap[(ap["period"] == y) & ap["apartment_code"].isin(cb)]
                    if len(sub) >= 3:
                        rows.append({"연도": f"{y}년", "구분": f"{gname} {b} 평균", "값": _agg_how(sub["per_hh"], sub["hh"]),
                                     "설명": f"{gname}의 {b}만으로 구성된 단지 {len(sub)}개 평균"})
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    present = set(df["구분"])
    est_kinds = [f"{b} 추정" for b in comp_c.index if f"{b} 추정" in present]
    GRAY = "#cfd3da"
    # 각 막대 바로 오른쪽에 짝이 되는 구·군 평균(연한 회색)을 붙인다
    kinds, colors = ["이 단지 전체"], [APT_COLOR]
    if f"{gname} 전체 평균" in present:
        kinds.append(f"{gname} 전체 평균"); colors.append(GRAY)
    for b in comp_c.index:
        if f"{b} 추정" in present:
            kinds.append(f"{b} 추정"); colors.append(BAND_COLORS[b])
        if f"{gname} {b} 평균" in present:
            kinds.append(f"{gname} {b} 평균"); colors.append(GRAY)
    years = [f"{y}년" for y in cal]

    # ── 가로 점선: 비교 범위(전체 / 같은 구·군)의 평균 ──
    recent = cal[-n_recent:]
    stat = ap[ap["period"].isin(recent)].groupby("apartment_code").agg(v=("per_hh", "mean"), w=("hh", "mean"))
    gu_of = master.set_index("apartment_code")["sigungu"]
    my_gu = gu_of.get(code)
    sp_all = ctx["single"].join(stat, how="inner").dropna(subset=["v"]) if pool is not None else None
    if sp_all is not None:
        sp_all = sp_all[sp_all.index != code]
    lines = []
    pl = stat
    if len(pl):
        lines.append(("전체 평균", _agg_how(pl["v"], pl["w"]), "#8b8f98", "#4b5160"))
    if sp_all is not None:
        for b in comp_c.index:
            pb = sp_all[sp_all["band"] == b]
            if len(pb) >= 3:
                lines.append((f"전체 {b} 단지 평균", _agg_how(pb["v"], pb["w"]), LINE_COLORS[b], LINE_TEXT[b]))
    ldf = pd.DataFrame([{"구분": n, "값": v, "c": c, "tc": t, "라벨": f"{n.replace(' 단지 평균', '').replace(' 전체 평균', '')} {v:,.0f}".replace("전체 전체", "전체")}
                        for n, v, c, t in lines])

    ymax = max([float(df["값"].max())] + ([float(ldf["값"].max())] if len(ldf) else []))
    ytop = ymax * 1.14
    thr = ytop * 0.048
    if len(ldf):
        ldf = ldf.sort_values("값", ascending=False).reset_index(drop=True)
        ylab = []
        for v in ldf["값"]:
            ylab.append(float(v) if not ylab else min(float(v), ylab[-1] - thr))
        ldf["ylab"] = ylab   # 라벨끼리 겹치지 않게 아래로 밀어 배치

    _DL[code] = (df.copy(), ldf.copy() if len(ldf) else pd.DataFrame(columns=["구분", "값"]), list(recent))
    ysc = alt.Scale(domain=[0, ytop], nice=False)
    base = alt.Chart(df)
    bars = base.mark_bar(size=28 if len(kinds) <= 4 else 20, cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("연도:N", sort=years, title=None, axis=alt.Axis(grid=False, ticks=False, labelAngle=0, labelFontSize=13)),
        xOffset=alt.XOffset("구분:N", sort=kinds),
        y=alt.Y("값:Q", title=unit_label, scale=ysc, axis=alt.Axis(format=",.0f", tickCount=8)),
        color=alt.Color("구분:N", scale=alt.Scale(domain=kinds, range=colors), legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("연도:N"), alt.Tooltip("구분:N"), alt.Tooltip("값:Q", title=unit_label, format=",.1f"),
                 alt.Tooltip("설명:N")],
    )
    txt = base.mark_text(baseline="bottom", dy=-5, color=INK, font=FONT, fontSize=12 if len(kinds) <= 4 else 10, fontWeight=600).encode(
        x=alt.X("연도:N", sort=years), xOffset=alt.XOffset("구분:N", sort=kinds), y=alt.Y("값:Q", scale=ysc),
        text=alt.Text("값:Q", format=",.0f"))
    layers = [bars, txt]
    if len(ldf):
        lscale = alt.Scale(domain=ldf["구분"].tolist(), range=ldf["c"].tolist())
        tscale = alt.Scale(domain=ldf["구분"].tolist(), range=ldf["tc"].tolist())
        layers.append(alt.Chart(ldf).mark_rule(strokeDash=[6, 4], strokeWidth=1.8).encode(
            y=alt.Y("값:Q", scale=ysc), color=alt.Color("구분:N", scale=lscale, legend=None),
            tooltip=[alt.Tooltip("구분:N"), alt.Tooltip("값:Q", title=unit_label, format=",.1f")]))
        layers.append(alt.Chart(ldf).mark_text(align="left", baseline="bottom", dy=-2, font=FONT, fontSize=12,
                                               fontWeight=600, stroke="white", strokeWidth=3, strokeOpacity=0.9,
                                               strokeJoin="round").encode(
            x=alt.value(6), y=alt.Y("ylab:Q", scale=ysc), text="라벨:N"))
        layers.append(alt.Chart(ldf).mark_text(align="left", baseline="bottom", dy=-2, font=FONT, fontSize=12,
                                               fontWeight=600).encode(
            x=alt.value(6), y=alt.Y("ylab:Q", scale=ysc), text="라벨:N",
            color=alt.Color("구분:N", scale=tscale, legend=None)))
    return style(alt.layer(*layers).resolve_scale(color="independent").properties(height=430))


def render_pyeong_table(codes, disp, ctx):
    """평형별 세대 구성 (+ 추정 평균)."""
    cal_all = calendar_cols(ap["period"].unique())
    if not cal_all or ctx["units"].empty:
        return
    recent = cal_all[-n_recent:]
    stat = (ap[ap["period"].isin(recent)].groupby("apartment_code").agg(v=("per_hh", "mean"), w=("hh", "mean")))
    single = ctx["single"].join(stat, how="inner").dropna(subset=["v"])
    chart_title("평형별 세대 구성", "공급평형 기준(20평형=30평 미만, 30평형=30~39평, 40평형=40~49평) · 세대수"
                if not ctx["ref"] else f"최근 {len(recent)}개년 평균({recent[0]}~{recent[-1]}) · {unit_label} · 평형별 값은 추정치")
    for code in codes:
        if len(codes) > 1:
            st.markdown(f"**{disp[code]}**")
        comp_c, total_hh = _apt_bands(code, ctx)
        est = None
        if ctx["ref"]:
            pool = single[single.index != code]
            if ctx["scope"].startswith("같은"):
                pool = pool[pool["sigungu"] == master.set_index("apartment_code")["sigungu"].get(code)]
            bench = {}
            for b in comp_c.index:
                pb = pool[pool["band"] == b]
                bench[b] = _agg_how(pb["v"], pb["w"]) if len(pb) >= 3 else np.nan
            est = est_split(stat["v"].get(code, np.nan), comp_c, bench)
        table = []
        for b, n in comp_c.items():
            row_t = {"평형": b, "이 단지 세대수": n, "비중(%)": n / total_hh * 100 if total_hh else np.nan}
            if ctx["ref"]:
                row_t[f"추정 평균({unit_label})"] = est[b] if est else np.nan
            table.append(row_t)
        if table:
            t = pd.DataFrame(table).set_index("평형")
            fmt_t = {"이 단지 세대수": "{:,.0f}", "비중(%)": "{:.1f}", f"추정 평균({unit_label})": "{:,.0f}"}
            show_df(t.style.format({k: v for k, v in fmt_t.items() if k in t.columns}, na_rep="-"))
        if ctx["ref"] and not est:
            st.caption("이 단지는 한 평형으로만 구성되어 있거나, 비교할 단일평형 단지가 부족해 평형별 추정치를 만들 수 없습니다.")
    if not ctx["ref"]:
        return
    st.caption("※ 평형별 값은 **추정치**입니다. 가스 사용량은 단지 단위로만 집계되어 한 단지 안의 평형별 실측값은 없습니다. "
               "‘한 평형으로만 구성된 단지(등록 세대의 90% 이상)’들의 평형별 상대 사용량(예: 30평형은 20평형보다 몇 % 더 쓰는지)을 "
               "이 단지의 세대 구성에 맞춰 나눈 값이며, 세대수 가중평균은 이 단지의 실제 전체 평균과 같습니다. "
               "점선은 전체 단지 평균입니다.")


# ── 단지 상세 (검색 탭·지도 탭 공용) ─────────────────────────
def build_yearly_download(code, name, own_rows):
    """연도별 평균 사용량 표(가로형)와 원자료(세로형)를 만든다. 그래프에 쓴 값과 같은 숫자."""
    stash = _DL.get(code)
    rows = []
    for _, r in own_rows[own_rows["period"].astype(str).str.isdigit()].sort_values("period").iterrows():
        y = f"{r['period']}년"
        rows += [
            {"연도": y, "구분": f"이 단지 세대당 사용량 (실측)", "값": float(r["per_hh"]), "단위": f"{unit_label}", "설명": "사용량 ÷ 월평균 계량기 수"},
            {"연도": y, "구분": "이 단지 사용량 합계", "값": float(r["usage"]), "단위": unit_label.split("/")[0], "설명": "12개월이 모두 있는 연도만"},
            {"연도": y, "구분": "이 단지 세대수 (월평균 계량기 수)", "값": float(r["hh"]), "단위": "세대", "설명": ""},
        ]
    if stash is not None:
        df, ldf, recent = stash
        for _, r in df.iterrows():
            if r["구분"] == "이 단지 전체":
                continue  # 위에서 실측으로 이미 포함
            rows.append({"연도": r["연도"], "구분": r["구분"], "값": float(r["값"]), "단위": unit_label, "설명": r["설명"]})
        for _, r in ldf.iterrows():
            rows.append({"연도": f"최근 {len(recent)}개년 평균 기준선 ({recent[0]}-{recent[-1]})", "구분": r["구분"],
                         "값": float(r["값"]), "단위": unit_label, "설명": "그래프의 가로 점선"})
    if not rows:
        return None, None
    long_ = pd.DataFrame(rows)
    long_.insert(0, "단지명", name)
    long_.insert(0, "단지코드", code)
    yr = long_[long_["연도"].str.endswith("년") & ~long_["연도"].str.startswith("최근")]
    wide = yr.pivot_table(index=["구분", "단위"], columns="연도", values="값", aggfunc="first", sort=False).reset_index()
    wide.columns.name = None
    ref = long_[long_["연도"].str.startswith("최근")][["구분", "값"]]
    if len(ref) and stash is not None:
        rcol = f"최근 {len(stash[2])}개년 평균 기준선"
        mp = ref.set_index("구분")["값"].to_dict()
        wide[rcol] = wide["구분"].map(lambda k: mp.get(k))
        extra = pd.DataFrame([{"구분": k, "단위": unit_label, rcol: v} for k, v in mp.items() if k not in set(wide["구분"])])
        wide = pd.concat([wide, extra], ignore_index=True)
    order = {"이 단지 세대당 사용량 (실측)": 0}
    wide["_o"] = wide["구분"].map(lambda k: order.get(k, 1 if "추정" in k else (3 if ("사용량 합계" in k or "세대수" in k) else 2)))
    wide = wide.sort_values("_o", kind="stable").drop(columns="_o").reset_index(drop=True)
    return wide, long_


def render_apartments(codes, info_open=False, ns: str = ""):
    names = master.set_index("apartment_code")["apartment_name"]
    disp = {c: f"{names[c]} ({c})" for c in codes}
    slots = {disp[c]: SERIES[i] for i, c in enumerate(codes)}  # 선택 순서대로 고정 배정
    sel = ap_all[ap_all["apartment_code"].isin(codes)].copy()
    sel["단지"] = sel["apartment_code"].map(disp)

    # 연도별 표
    pv = sel.pivot_table(index="단지", columns="period", values="per_hh", aggfunc="first")
    cal = calendar_cols(pv.columns)
    tbl = pv[cal + ([TTM] if TTM in pv.columns else [])].copy()
    if cal:
        recent = cal[-n_recent:]
        tbl[f"최근{len(recent)}개년 평균({recent[0]}~{recent[-1]})"] = recent_pooled(sel, "단지", W_AVG, recent).reindex(pv.index)
        if len(cal) >= 3:
            tbl[f"3개년 이동평균({cal[-1]})"] = pv[cal].T.rolling(3, min_periods=3).mean().T[cal[-1]]

    ctx = pyeong_ctx(ns)
    chart_title("연도별 세대당 사용량", f"{unit_label}" + (" · 파랑=이 단지 전체(실측), 주황 계열=이 단지 평형별 추정" if ctx["ref"] else " · 파랑=이 단지 전체(실측)")
                + f" · 점선=전체 평균(최근 {n_recent}개년)" + (" · 연한 회색 막대=같은 구·군 평균" if ctx.get("gu") else ""))
    if tbl.empty or not cal:
        st.warning("선택한 단지는 12개월이 모두 채워진 연도가 없습니다.")
    else:
        if len(codes) == 1:
            ch = year_pyeong_chart(codes[0], ctx, cal) if not ctx["units"].empty else None
            if ch is not None:
                show_alt(ch)
            else:
                one = pv.loc[disp[codes[0]], cal].dropna()
                bdf = pd.DataFrame({"그룹": [f"{c}년" for c in one.index], "값": one.values})
                show_alt(bar_chart(bdf, unit_label))
        else:
            gl = pv[cal].reset_index().melt(id_vars="단지", var_name="연도", value_name="값").dropna()
            show_alt(grouped_bar_chart(gl, unit_label, slots))
        show_df(fmt_table(tbl))

    # 비교 기준(같은 구 / 같은 면적대 / 같은 준공 연대)
    if cal:
        recent = cal[-n_recent:]
        st.markdown(f"**비교 기준 대비** · 최근 {len(recent)}개년 평균({recent[0]}\\~{recent[-1]}), {how}")
        rows = []
        ap_c = ap_all.copy()
        ap_c["decade"] = make_built_group(ap_c["built_year"], "10년 단위(연대)")
        tabs_by = {
            "sigungu": group_period_table(ap_c, "sigungu", how),
            "area_band": group_period_table(ap_c, "area_band", how),
            "decade": group_period_table(ap_c, "decade", how),
        }
        mi = master.set_index("apartment_code")
        for code in codes:
            r = mi.loc[code]
            dec = make_built_group(pd.Series([r["built_year"]]), "10년 단위(연대)").iloc[0]
            own = recent_pooled(sel, "단지", W_AVG, recent).get(disp[code], np.nan)

            def ref(key, grp):
                t = tabs_by[key]
                cols = [c for c in recent if c in t.columns]
                return t.loc[grp, cols].mean() if grp in t.index and cols else np.nan

            g_gu, g_ar, g_de = ref("sigungu", r["sigungu"]), ref("area_band", r["area_band"]), ref("decade", dec)
            rows.append({
                "단지": disp[code],
                "이 단지": own,
                f"{r['sigungu']} 평균": g_gu,
                f"면적대 평균({r['area_band']})": g_ar,
                f"준공 연대 평균({dec})": g_de,
                "구 평균 대비(%)": (own / g_gu - 1) * 100 if pd.notna(own) and pd.notna(g_gu) else np.nan,
            })
        cmp_df = pd.DataFrame(rows).set_index("단지")
        show_df(cmp_df.style.format("{:,.1f}", na_rep="-"))

    # 월별 추이
    chart_title("월별 세대당 사용량", f"{unit}/세대/월 · 선택한 상품 합산 · 점에 마우스를 올리면 값이 보입니다")
    mf = fact[fact["apartment_code"].isin(codes)]
    mm = mf.groupby(["apartment_code", "sales_ym"], as_index=False).agg(
        u=(val_col, "sum"), c=("metered_row_cnt", "sum")
    )
    mm["값"] = mm["u"] / mm["c"]
    mm["단지"] = mm["apartment_code"].map(disp)
    mm = mm.rename(columns={"sales_ym": "월"})[["월", "단지", "값"]]

    # 평형 선택(전체 / 20평형 / 30평형 …): 선택한 평형의 월별 추정 사용량을 함께 표시
    band_pick = "전체"
    stash_m = _DL.get(codes[0]) if len(codes) == 1 else None
    if stash_m is not None:
        ydf = stash_m[0]
        bands_m = [k[:-3] for k in ydf["구분"].unique() if str(k).endswith(" 추정")]
        if bands_m:
            band_pick = st.segmented_control("평형 선택", ["전체"] + bands_m, default="전체",
                                             key=f"mon_band_{ns}{codes[0]}", label_visibility="collapsed") or "전체"
    if band_pick != "전체":
        yo = ydf[ydf["구분"] == "이 단지 전체"].set_index("연도")["값"]
        ye = ydf[ydf["구분"] == f"{band_pick} 추정"].set_index("연도")["값"]
        ratio = {int(k[:-1]): ye[k] / yo[k] for k in ye.index if k in yo.index and yo[k]}
        if ratio:
            last_r = ratio[max(ratio)]
            mb = mm.copy()
            mb["값"] = mb["값"] * mb["월"].dt.year.map(lambda y: ratio.get(int(y), last_r))
            nm = f"{disp[codes[0]]} · {band_pick} 추정"
            mb["단지"] = nm
            mm = pd.concat([mm, mb], ignore_index=True)
            slots = {**slots, nm: BAND_COLORS.get(band_pick, "#d9824a")}
            st.caption(f"{band_pick} 월별 값은 **추정치**입니다. 연도별 ‘{band_pick} 추정 ÷ 이 단지 전체’ 비율을 월별 실측에 곱했고 "
                       "(계절 패턴은 단지 전체와 같다고 가정), 해당 연도 자료가 없는 달은 가장 최근 연도의 비율을 사용합니다.")
    show_alt(monthly_chart(mm, f"{unit}/세대/월", slots))

    render_pyeong_table(codes, disp, ctx)

    info = master[master["apartment_code"].isin(codes)][
        ["apartment_code", "apartment_name", "sigungu", "address", "built_year", "households", "units", "area_band"]
    ].rename(columns={
        "apartment_code": "코드", "apartment_name": "단지명", "sigungu": "구·군", "address": "주소",
        "built_year": "준공연도", "households": "세대수(정보)", "units": "세대수(면적등록)", "area_band": "면적대",
    })
    _u = load_units_safe()
    info["전용면적별 세대수"] = info["코드"].map(lambda c: area_text(c, _u))
    with st.expander("단지 기본 정보", expanded=info_open):
        show_df(info.style.format({"세대수(정보)": "{:,.0f}", "세대수(면적등록)": "{:,.0f}", "준공연도": "{:.0f}"}, na_rep="-"),
                hide_index=True)

    # ── 연도별 평균 사용량 데이터 다운로드 (가장 하단) ──
    st.markdown("#### ⬇ 연도별 평균 사용량 데이터 다운로드")
    for code in codes:
        wide, long_ = build_yearly_download(code, names[code], sel[sel["apartment_code"] == code])
        if wide is None:
            continue
        st.caption(f"**{disp[code]}** · 위 그래프의 막대(이 단지 전체·평형별 추정·구·군 평균)와 점선(전체 평균) 값, 사용량·세대수 원자료 포함")
        show_df(wide.style.format({c: "{:,.1f}" for c in wide.columns if c not in ("구분", "설명", "단위")}, na_rep="-"),
                hide_index=True)
        d1, d2 = st.columns(2)
        d1.download_button("⬇ 연도별 표 (가로형 CSV)", wide.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"연도별사용량_{names[code]}_가로형.csv", mime="text/csv", key=f"dl_w_{ns}{code}")
        d2.download_button("⬇ 원자료 (세로형 CSV)", long_.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"연도별사용량_{names[code]}_세로형.csv", mime="text/csv", key=f"dl_l_{ns}{code}")


# ── 지도 ─────────────────────────────────────────────────────
MAP_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]  # 한 가지 파랑, 연함 → 진함
MAP_STYLE = "https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json"


def hex_rgb(h: str, a: int = 230) -> list:
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)] + [a]


def selected_map_code():
    """지도에서 클릭한 단지의 코드 (없으면 None). 위젯 상태에서 읽는다."""
    state = st.session_state.get("apt_map")
    try:
        objs = (state["selection"]["objects"] or {}).get("apts") or []
        return objs[0].get("apartment_code") if objs else None
    except Exception:
        return None


@st.cache_data(ttl=86400, show_spinner=False)
def load_road(name: str = "달구벌대로") -> pd.DataFrame:
    """도로명주소 좌표에서 도로 중심선(서→동)을 근사해 만든다."""
    sql = f"""
    SELECT lon, lat FROM `{DATASET}.pbi_ref_addr_geo`
    WHERE REGEXP_CONTAINS(address, r'{name} [0-9]+(-[0-9]+)?$') AND lat IS NOT NULL AND lon IS NOT NULL
    """
    d = get_client().query(sql).to_dataframe()
    if d.empty:
        return d
    d["lon"] = pd.to_numeric(d["lon"]); d["lat"] = pd.to_numeric(d["lat"])
    d["bin"] = (d["lon"] / 0.004).round()
    line = d.groupby("bin").agg(lon=("lon", "median"), lat=("lat", "median"), n=("lon", "size"))
    line = line[line["n"] >= 2].sort_values("lon").reset_index(drop=True)
    return line[["lon", "lat"]]


def load_road_safe():
    try:
        return load_road()
    except Exception:
        return pd.DataFrame(columns=["lon", "lat"])


def render_map_tab():
    cal_all = calendar_cols(ap["period"].unique())
    if not cal_all:
        st.warning("12개월이 모두 채워진 연도 데이터가 없습니다.")
        return
    recent = cal_all[-n_recent:]
    val = recent_pooled(ap, "apartment_code", W_AVG, recent).rename("값").reset_index()
    m = master.merge(val, on="apartment_code", how="inner").dropna(subset=["lat", "lon"]).copy()
    if m.empty:
        st.info("지도에 표시할 단지가 없습니다. 상품·구·군 선택을 확인하세요.")
        return

    # 값이 비슷한 단지끼리 5단계로 묶어 한 가지 파랑의 농도로 표시
    codes_q = pd.qcut(m["값"], 5, labels=False, duplicates="drop")
    nb = int(codes_q.max()) + 1
    picks = np.linspace(0, len(MAP_RAMP) - 1, nb).round().astype(int)
    ramp = [MAP_RAMP[i] for i in picks]
    m["bin"] = codes_q.astype(int)
    m["color"] = m["bin"].map(lambda b: hex_rgb(ramp[b]))
    m["단지"] = m["apartment_name"].fillna("-")
    m["구"] = m["sigungu"].fillna("-")
    m["준공"] = m["built_year"].map(lambda y: f"{int(y)}년" if pd.notna(y) else "미상")
    m["값_txt"] = m["값"].map(lambda v: f"{v:,.1f} {unit_label}")
    m["세대"] = pd.to_numeric(m["households"], errors="coerce").map(lambda v: f"{int(v):,}세대" if pd.notna(v) else "세대수 미상")

    chart_title(f"단지별 세대당 사용량 지도 · 최근 {len(recent)}개년 평균({recent[0]}~{recent[-1]})",
                "점을 클릭하면 아래에 그 단지의 사용량이 표시됩니다 · 색이 진할수록 사용량이 많음 · 주황색 선은 달구벌대로")

    # 이름 목록 + 현재 선택 (지도 클릭 또는 이름 선택, 가장 최근에 바꾼 쪽이 우선)
    labels = {f"{r.단지} · {r.구} ({r.apartment_code})": r.apartment_code
              for r in m.sort_values(["구", "단지"]).itertuples()}
    NONE_PICK = "(지도에서 선택)"
    click_code = selected_map_code()
    if click_code != st.session_state.get("_last_click"):   # 지도 클릭이 새로 일어남
        st.session_state["_last_click"] = click_code
        if click_code:
            st.session_state["_sel_code"] = click_code
    sel_code = st.session_state.get("_sel_code")
    if sel_code not in set(m["apartment_code"]):
        sel_code = None

    layers = []
    road = load_road_safe()
    if len(road) >= 2:
        path = [[float(x), float(y)] for x, y in zip(road["lon"], road["lat"])]
        mid = path[len(path) // 2]
        layers.append(pdk.Layer("PathLayer", id="road", data=[{"path": path}], get_path="path",
                                get_color=[244, 162, 97, 170], width_min_pixels=4, get_width=30,
                                pickable=False))
        road_labels = [{"pos": path[int(len(path) * f)], "t": "달구벌대로"} for f in (0.15, 0.5, 0.85)]
        layers.append(pdk.Layer("TextLayer", id="road_label", data=road_labels, get_position="pos",
                                get_text="t", get_size=14, get_color=[214, 122, 52, 255],
                                get_text_anchor="'middle'", get_alignment_baseline="'bottom'",
                                font_family="'Malgun Gothic','Noto Sans KR',sans-serif",
                                font_weight=700, outline_width=3, outline_color=[255, 255, 255, 230],
                                background=False, billboard=True))
    layers.append(pdk.Layer(
        "ScatterplotLayer", id="apts",
        data=m[["apartment_code", "단지", "구", "준공", "세대", "값_txt", "lat", "lon", "color"]],
        get_position="[lon, lat]", get_fill_color="color", get_radius=70,
        radius_min_pixels=4, radius_max_pixels=14, pickable=True, auto_highlight=True,
        highlight_color=[25, 25, 25, 90],
    ))
    view_lat, view_lon, view_zoom = float(m["lat"].mean()), float(m["lon"].mean()), 10.5
    if sel_code:
        one = m[m["apartment_code"] == sel_code].iloc[[0]]
        view_lat, view_lon, view_zoom = float(one["lat"].iloc[0]), float(one["lon"].iloc[0]), 12.5
        red = [220, 38, 38]
        layers.append(pdk.Layer(  # 바깥 붉은 후광
            "ScatterplotLayer", id="picked_halo", data=one[["lat", "lon"]], get_position="[lon, lat]",
            get_fill_color=red + [70], stroked=False, get_radius=120,
            radius_min_pixels=18, radius_max_pixels=34, pickable=False))
        layers.append(pdk.Layer(  # 붉은 점 + 흰 테두리
            "ScatterplotLayer", id="picked", data=one[["lat", "lon"]], get_position="[lon, lat]",
            get_fill_color=red + [255], get_line_color=[255, 255, 255, 255], stroked=True,
            line_width_min_pixels=2, get_radius=90, radius_min_pixels=9, radius_max_pixels=18,
            pickable=False))
        layers.append(pdk.Layer(  # 단지명
            "TextLayer", id="picked_name", data=one.assign(t=one["단지"])[["lat", "lon", "t"]],
            get_position="[lon, lat]", get_text="t", get_size=15, get_color=[185, 28, 28, 255],
            get_pixel_offset=[0, -26], font_family="'Malgun Gothic','Noto Sans KR',sans-serif",
            font_weight=700, outline_width=4, outline_color=[255, 255, 255, 240], billboard=True))
    deck = pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=view_lat, longitude=view_lon, zoom=view_zoom, pitch=0),
        tooltip={"html": "<b>{단지}</b><br>{구} · 준공 {준공} · {세대}<br>세대당 {값_txt}",
                 "style": {"backgroundColor": "#191919", "color": "#ffffff", "fontSize": "13px",
                           "padding": "8px 10px", "borderRadius": "6px"}},
        map_style=MAP_STYLE,
    )
    try:
        st.pydeck_chart(deck, on_select="rerun", selection_mode="single-object", key="apt_map",
                        width="stretch", height=520)
    except TypeError:  # 구버전 Streamlit: 클릭 선택 없이 지도만 표시
        st.pydeck_chart(deck)
        st.caption("이 Streamlit 버전에서는 지도 클릭 선택을 지원하지 않습니다. 아래 검색을 이용하세요.")

    # 범례 (단계별 값 범위)
    parts = []
    for b in range(nb):
        sub = m[m["bin"] == b]["값"]
        parts.append(
            f"<span style='display:inline-flex;align-items:center;margin-right:16px;font-size:12.5px'>"
            f"<span style='width:12px;height:12px;border-radius:50%;background:{ramp[b]};margin-right:6px'></span>"
            f"{sub.min():,.0f} ~ {sub.max():,.0f}</span>"
        )
    st.markdown("".join(parts) + f"<span style='font-size:12.5px;opacity:.7'>({unit_label})</span>",
                unsafe_allow_html=True)
    st.caption(f"좌표가 있고 12개월 데이터가 있는 단지 {len(m):,}개만 표시됩니다.")

    # 이름으로 찾기 (지도 클릭 대신)
    opts = [NONE_PICK] + list(labels.keys())
    code_to_label = {v: k for k, v in labels.items()}
    cur_idx = opts.index(code_to_label[sel_code]) if sel_code in code_to_label else 0

    box_key = f"map_pick_box_{sel_code}"

    def _on_pick():
        v = st.session_state.get(box_key, NONE_PICK)
        st.session_state["_sel_code"] = labels.get(v)

    st.selectbox("또는 이름으로 찾기 (선택하면 지도에 붉은색으로 표시)", opts, index=cur_idx,
                 key=box_key, on_change=_on_pick)
    code = sel_code
    if code:
        st.divider()
        row = m[m["apartment_code"] == code].iloc[0]
        st.subheader(f"🏢 {row['단지']}")
        st.caption(f"{row['구']} · 준공 {row['준공']} · {row['값_txt']} (최근 {len(recent)}개년 평균)")
        import html as _html
        _units = load_units_safe()
        _u = _units[_units["apartment_code"] == code]
        _c = _u[_u["band"].isin(PY_BANDS)].groupby("band")["hh"].sum().reindex(PY_BANDS).dropna()
        _c = _c[_c > 0]
        py_txt = " · ".join(f"{b} {n / _c.sum() * 100:.0f}%" for b, n in _c.items()) if len(_c) else "-"
        cells = [("단지코드", code), ("단지명", row["단지"]), ("구·군", row["구"]), ("준공연도", row["준공"]),
                 ("세대수", row["세대"]), ("평형대(공급·세대비중)", py_txt),
                 ("면적대(공급평형 평균 기준)", row.get("area_band") or "-"),
                 (f"최근 {len(recent)}개년 평균 ({unit_label})", f"{float(row['값']):,.0f}")]
        th = "".join(f"<th>{_html.escape(str(k))}</th>" for k, _ in cells)
        td = "".join(f"<td>{_html.escape(str(v))}</td>" for _, v in cells)
        st.markdown(
            "<style>.apt-info{width:100%;border-collapse:collapse;font-size:13.5px;margin:4px 0 6px 0}"
            ".apt-info th{text-align:left;font-weight:500;opacity:.65;padding:6px 10px;border-bottom:1px solid rgba(128,128,128,.3)}"
            ".apt-info td{padding:8px 10px;font-weight:600}</style>"
            f"<table class='apt-info'><tr>{th}</tr><tr>{td}</tr></table>"
            f"<div style='font-size:13px;margin:2px 10px'><span style='opacity:.65'>주소</span> "
            f"{_html.escape(str(row.get('address') or '-'))}</div>"
            f"<div style='font-size:13px;margin:4px 10px 10px'><span style='opacity:.65'>전용면적별 세대수</span> "
            f"{_html.escape(area_text(code, _units))}</div>",
            unsafe_allow_html=True)
        render_apartments([code], ns="_map")
    else:
        st.info("지도에서 점을 클릭하거나 위에서 이름으로 찾으세요.")



# ── 유사단지 찾기 ────────────────────────────────────────────
def render_similar():
    chart_title("유사단지 찾기", "검색한 단지와 준공연도·공급평형·세대수가 비슷한 단지를 지도에 표시합니다 "
                                  "(세부 조건과 상관없이 선택한 용도·요금 기준 전체 단지에서 찾습니다)")
    cal_all = calendar_cols(ap_base["period"].unique())
    if not cal_all:
        st.info("12개월이 채워진 연도 데이터가 없습니다.")
        return
    recent = cal_all[-n_recent:]
    val = recent_pooled(ap_base, "apartment_code", W_AVG, recent).rename("값").reset_index()
    pool = master.merge(val, on="apartment_code", how="inner").copy()
    pool["hh_n"] = pd.to_numeric(pool["households"], errors="coerce")
    pool["by"] = pd.to_numeric(pool["built_year"], errors="coerce")
    pool["py"] = pd.to_numeric(pool["avg_py"], errors="coerce")

    kw = st.text_input("기준 단지 검색 (일부만 입력해도 됨)", placeholder="예: 범어, 센트럴, 푸르지오", key="sim_kw")
    if not kw.strip():
        st.info("아파트명을 입력하면 후보가 나옵니다. 하나를 고르면 비슷한 단지를 지도에 표시합니다.")
        return
    cand = pool[pool["apartment_name"].fillna("").str.contains(kw.strip(), case=False, regex=False)]
    if cand.empty:
        st.warning("검색 결과가 없습니다. (선택한 상품·기간 기준으로 12개월 데이터가 있는 단지만 대상)")
        return
    cand = cand.sort_values(["sigungu", "apartment_name"]).copy()

    def _lab(r):
        yr = f"{int(r.by)}년" if pd.notna(r.by) else "준공 미상"
        hh = f"{int(r.hh_n):,}세대" if pd.notna(r.hh_n) else "세대수 미상"
        return f"{r.apartment_name} · {r.sigungu} · {yr} · {hh} ({r.apartment_code})"

    cand["label"] = cand.apply(_lab, axis=1)
    pick = st.selectbox(f"기준 단지 선택 (검색 결과 {len(cand)}건)", cand["label"].tolist(), key="sim_pick")
    tg = cand[cand["label"] == pick].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    yr_tol = c1.slider("준공연도 차이 (±년)", 0, 20, 5, key="sim_yr")
    py_tol = c2.slider("평형 차이 (±평)", 1, 15, 3, key="sim_py",
                       help="단지 내 세대별 공급평형의 평균 기준 (공급면적 ≈ 평형×3.3㎡)")
    hh_r = c3.slider("세대수 범위 (기준의 몇 % 이상)", 20, 90, 50, step=10, key="sim_hh",
                     help="예: 50% → 기준 단지 세대수의 0.5배 ~ 2배 사이") / 100
    top_n = c4.slider("최대 표시 단지 수", 5, 100, 30, step=5, key="sim_n")
    same_gu = st.toggle("같은 구·군 안에서만 찾기", value=False, key="sim_gu")

    tg_by, tg_py, tg_hh = tg["by"], tg["py"], tg["hh_n"]
    miss = [n for n, v in (("준공연도", tg_by), ("평형", tg_py), ("세대수", tg_hh)) if pd.isna(v)]
    if miss:
        st.warning("기준 단지에 " + "·".join(miss) + " 정보가 없어, 그 항목은 비교에서 제외합니다.")
    c = pool[pool["apartment_code"] != tg["apartment_code"]].copy()
    if same_gu:
        c = c[c["sigungu"] == tg["sigungu"]]
    d_parts = []
    if pd.notna(tg_by):
        c = c[(c["by"] - tg_by).abs() <= yr_tol]
        d_parts.append((c["by"] - tg_by).abs() / max(yr_tol, 1))
    if pd.notna(tg_py):
        c = c[(c["py"] - tg_py).abs() <= py_tol]
        d_parts.append((c["py"] - tg_py).abs() / py_tol)
    if pd.notna(tg_hh) and tg_hh > 0:
        c = c[(c["hh_n"] >= tg_hh * hh_r) & (c["hh_n"] <= tg_hh / hh_r)]
        d_parts.append(np.log(c["hh_n"] / tg_hh).abs() / np.log(1 / hh_r))
    if c.empty:
        st.info("조건에 맞는 유사단지가 없습니다. 위 범위를 넓혀 보세요.")
        return
    dist = pd.concat([x.reindex(c.index) for x in d_parts], axis=1).mean(axis=1) if d_parts else pd.Series(0.0, index=c.index)
    c["유사도"] = ((1 - dist.clip(0, 1)) * 100).round(0)
    c = c.sort_values(["유사도", "hh_n"], ascending=[False, False]).head(top_n).copy()
    c["단지"] = c["apartment_name"].fillna("-")
    c["구"] = c["sigungu"].fillna("-")
    c["준공"] = c["by"].map(lambda y: f"{int(y)}년" if pd.notna(y) else "미상")
    c["평형"] = c["py"].map(lambda v: f"{v:.0f}평" if pd.notna(v) else "-")
    c["세대"] = c["hh_n"].map(lambda v: f"{int(v):,}세대" if pd.notna(v) else "-")
    c["값_txt"] = c["값"].map(lambda v: f"{v:,.0f} {unit_label}")
    c["유사_txt"] = c["유사도"].map(lambda v: f"{v:.0f}점")

    # 요약
    w = c["hh_n"].fillna(c["hh_n"].median())
    sim_w = float((c["값"] * w).sum() / w.sum())
    sim_med = float(c["값"].median())
    k1, k2, k3 = st.columns(3)
    k1.metric(f"기준 단지 · 최근 {len(recent)}개년 평균", f"{tg['값']:,.0f} {unit_label}")
    k2.metric(f"유사단지 {len(c)}개 · 세대수 가중평균", f"{sim_w:,.0f}", f"{(tg['값'] / sim_w - 1) * 100:+.1f}% (기준 단지가 유사단지 대비)", delta_color="off")
    k3.metric("유사단지 중앙값", f"{sim_med:,.0f}", f"{(tg['값'] / sim_med - 1) * 100:+.1f}% (기준 단지가 유사단지 대비)", delta_color="off")

    # 지도
    layers = []
    cc = c.dropna(subset=["lat", "lon"])
    ramp = ["#a9cdf3", "#6fa8e6", "#3c82d4", "#1f5fb0", "#0f3f80"]
    cc = cc.assign(color=pd.cut(cc["유사도"], [-1, 40, 55, 70, 85, 101], labels=False).fillna(0).astype(int).map(lambda b: hex_rgb(ramp[b])))
    layers.append(pdk.Layer(
        "ScatterplotLayer", id="sim_pts",
        data=cc[["단지", "구", "준공", "평형", "세대", "값_txt", "유사_txt", "lat", "lon", "color"]],
        get_position="[lon, lat]", get_fill_color="color", get_radius=80, radius_min_pixels=6,
        radius_max_pixels=16, pickable=True, auto_highlight=True, highlight_color=[25, 25, 25, 90]))
    pts = cc[["lat", "lon"]]
    t_ok = pd.notna(tg["lat"]) and pd.notna(tg["lon"])
    if t_ok:
        one = pd.DataFrame([{"lat": float(tg["lat"]), "lon": float(tg["lon"]), "t": str(tg["apartment_name"])}])
        red = [220, 38, 38]
        layers.append(pdk.Layer("ScatterplotLayer", id="sim_halo", data=one, get_position="[lon, lat]",
                                get_fill_color=red + [70], stroked=False, get_radius=140,
                                radius_min_pixels=20, radius_max_pixels=38, pickable=False))
        layers.append(pdk.Layer("ScatterplotLayer", id="sim_target", data=one, get_position="[lon, lat]",
                                get_fill_color=red + [255], get_line_color=[255, 255, 255, 255], stroked=True,
                                line_width_min_pixels=2, get_radius=100, radius_min_pixels=10,
                                radius_max_pixels=20, pickable=False))
        layers.append(pdk.Layer("TextLayer", id="sim_name", data=one, get_position="[lon, lat]", get_text="t",
                                get_size=15, get_color=[185, 28, 28, 255], get_pixel_offset=[0, -28],
                                font_family="'Malgun Gothic','Noto Sans KR',sans-serif", font_weight=700,
                                outline_width=4, outline_color=[255, 255, 255, 240], billboard=True))
        pts = pd.concat([pts, one[["lat", "lon"]]])
    if pts.empty:
        st.info("좌표가 있는 유사단지가 없어 지도는 표시하지 못합니다. 아래 표를 확인하세요.")
    else:
        span = max(float(pts["lat"].max() - pts["lat"].min()), float(pts["lon"].max() - pts["lon"].min()), 0.01)
        zoom = float(np.clip(np.log2(360 / (span * 1.5)) - 0.3, 9, 13.5))
        deck = pdk.Deck(
            layers=layers,
            initial_view_state=pdk.ViewState(latitude=float(pts["lat"].mean()), longitude=float(pts["lon"].mean()),
                                             zoom=zoom, pitch=0),
            tooltip={"html": "<b>{단지}</b><br>{구} · 준공 {준공} · {평형} · {세대}<br>세대당 {값_txt}<br>유사도 {유사_txt}",
                     "style": {"backgroundColor": "#191919", "color": "#ffffff", "fontSize": "13px",
                               "padding": "8px 10px", "borderRadius": "6px"}},
            map_style=MAP_STYLE)
        try:
            st.pydeck_chart(deck, width="stretch", height=520)
        except TypeError:
            st.pydeck_chart(deck)
        st.caption("붉은 점 = 기준 단지 · 파란 점 = 유사단지 (진할수록 유사도 높음: 준공연도·평형·세대수 차이의 평균으로 계산한 0\\~100점)")

    tb = c[["단지", "구", "준공", "평형", "세대", "값", "유사도"]].copy()
    tb["기준 대비(%)"] = (tb["값"] / tg["값"] - 1) * 100
    tb = tb.rename(columns={"값": f"최근 {len(recent)}개년 평균 ({unit_label})"})
    show_df(tb.style.format({f"최근 {len(recent)}개년 평균 ({unit_label})": "{:,.0f}", "유사도": "{:.0f}", "기준 대비(%)": "{:+.1f}"})
            if hasattr(tb, "style") else tb, hide_index=True)
    st.download_button("⬇ 유사단지 목록 (CSV)", tb.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"유사단지_{tg['apartment_name']}.csv", mime="text/csv", key="sim_dl")


# 탭 대신 '보기 선택'을 쓴다: 선택한 화면만 그려서, 숨겨진 탭 안에서 지도가 빈 화면으로
# 나오는 문제를 피하고 화면 전환도 빨라진다.
VIEWS = ["면적별", "구청별", "준공연도별", "아파트 검색"]
try:
    view = st.segmented_control("보기", VIEWS, default=VIEWS[0], key="view", label_visibility="collapsed")
except AttributeError:  # 구버전 Streamlit
    view = st.radio("보기", VIEWS, horizontal=True, key="view", label_visibility="collapsed")
view = view or VIEWS[0]
st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

# ── 구청별 ───────────────────────────────────────────────────
if view == "구청별":
    render_group_tab(ap, "sigungu", how, n_recent, unit_label, key="gu",
                     sort_by_value=True, overall=overall_recent)

# ── 면적별 ───────────────────────────────────────────────────
if view == "면적별":
    st.caption(
        "면적대는 단지 내 세대별 ‘공급평형’의 평균으로 단지를 분류한 값입니다 (공급면적 ≈ 평형×3.3㎡). "
        "(사용량 테이블이 단지 단위라 세대별 면적과 직접 연결할 수 없음)."
    )
    render_group_tab(ap, "area_band", how, n_recent, unit_label,
                     order=AREA_LABELS + [AREA_NONE], key="area", overall=overall_recent,
                     extra=lambda: render_matrix(ap, how, n_recent, unit_label))

# ── 준공연도별 ───────────────────────────────────────────────
if view == "준공연도별":
    mode = st.radio("묶음 단위", ["경과년수 (신축·구축)", "10년 단위(연대)", "5년 단위", "연도별"], horizontal=True)
    ap_b = ap.copy()
    if mode.startswith("경과"):
        ap_b["built_grp"] = make_age_group(ap_b["built_year"], REF_YEAR)
        st.caption(f"경과년수 = {REF_YEAR}년 − 준공연도 · 신축 = 10년 이하, 구축 = 10년 초과")
        render_group_tab(ap_b, "built_grp", how, n_recent, unit_label, key="age", overall=overall_recent,
                         order=AGE_GROUPS + [BUILT_NONE])
    else:
        ap_b["built_grp"] = make_built_group(ap_b["built_year"], mode)
        render_group_tab(ap_b, "built_grp", how, n_recent, unit_label, key="built", overall=overall_recent)

# ── 아파트 검색 ──────────────────────────────────────────────
if view == "아파트 검색":
    kw = st.text_input("아파트명 검색 (일부만 입력해도 됨)", placeholder="예: 범어, 센트럴, 푸르지오")
    cand = master[master["apartment_code"].isin(ap_all["apartment_code"].unique())]
    if kw.strip():
        cand = cand[cand["apartment_name"].fillna("").str.contains(kw.strip(), case=False, regex=False)]
    else:
        cand = cand.iloc[0:0]

    if not kw.strip():
        st.info("아파트명을 입력하면 검색 결과가 나옵니다.")
    elif cand.empty:
        st.warning("검색 결과가 없습니다. (선택한 상품·기간 기준으로 12개월 데이터가 있는 단지만 표시)")
    else:
        cand = cand.sort_values(["sigungu", "apartment_name"]).copy()

        def label(r):
            yr = f"{int(r.built_year)}년" if pd.notna(r.built_year) else "준공 미상"
            hh = f"{int(r.households):,}세대" if pd.notna(r.households) else "세대수 미상"
            return f"{r.apartment_name} · {r.sigungu} · {yr} · {hh} ({r.apartment_code})"

        cand["label"] = cand.apply(label, axis=1)
        picked = st.multiselect(
            f"검색 결과 {len(cand)}건 — 비교할 단지 선택 (최대 8개)", cand["label"].tolist(),
            default=cand["label"].tolist()[:1], max_selections=len(SERIES),
        )
        codes = cand[cand["label"].isin(picked)]["apartment_code"].tolist()
        if codes:
            render_apartments(codes)

# ── 모든 화면 공통 하단: 지도 → 유사단지 찾기 ────────────────
st.divider()
render_map_tab()
st.divider()
render_similar()
