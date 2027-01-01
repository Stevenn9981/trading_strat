"""全局配置：路径、ETF 股票池、当前持仓、默认回测参数、数据源参数。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "data_cache"
PRICE_DIR = CACHE_DIR / "prices"
REPORT_DIR = ROOT / "reports"
LAST_UPDATE_JSON = CACHE_DIR / "last_update.json"
LOG_FILE = REPORT_DIR / "update.log"
LATEST_REPORT = REPORT_DIR / "latest.json"

for _d in (CACHE_DIR, PRICE_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------- 数据源 ----------------
# 股票池只含美股 ETF，不再需要纳指100成分抓取
ETF_ONLY = True
STOCKANALYSIS_API = "https://stockanalysis.com/api/symbol"
YAHOO_HOSTS = ["query1.finance.yahoo.com", "query2.finance.yahoo.com"]
REQUEST_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
REQUEST_TIMEOUT = 20
SLEEP_BETWEEN_REQUESTS = 0.35   # StockAnalysis 主源节流
YAHOO_SLEEP = 0.80              # Yahoo 备用源自适应节流起点
MAX_THROTTLE = 8.0
MAX_RETRIES = 6
PRIMARY_SOURCE = "stockanalysis"
PRIMARY_RANGE = "5Y"

DATA_START = "2014-01-01"          # Yahoo 补长历史时的起点
DEFAULT_BACKTEST_START = ""       # 空 = 按可用数据自动取（预热 1 年后）

# ---------------- 美股 ETF 池 ----------------
# group: core 宽基 / sector 行业主题 / bond 债券 / alternative 另类 /
#        international 海外 / country 单一国家
# 带 [持仓] 标记的为账户当前已持有的标的（由用户持仓截图录入）。
ETF_POOL: dict[str, tuple[str, str]] = {
    "SPY": ("SPDR S&P 500", "core"),
    "VOO": ("Vanguard S&P 500", "core"),
    "IVV": ("iShares Core S&P 500", "core"),
    "VTI": ("Vanguard Total US Market", "core"),
    "ITOT": ("iShares Core US Total Market", "core"),
    "SCHB": ("Schwab US Broad Market", "core"),
    "QQQ": ("Invesco QQQ (Nasdaq-100) [持仓]", "core"),
    "QQQM": ("Invesco Nasdaq-100", "core"),
    "DIA": ("SPDR Dow Jones", "core"),
    "IWM": ("iShares Russell 2000", "core"),
    "AVUV": ("Avantis U.S. Small Cap Value", "core"),
    "RSP": ("Invesco S&P 500 Equal Weight", "core"),
    "XLK": ("Technology Select Sector", "sector"),
    "VGT": ("Vanguard Information Tech", "sector"),
    "XLF": ("Financial Select Sector", "sector"),
    "XLV": ("Health Care Select Sector", "sector"),
    "XLE": ("Energy Select Sector", "sector"),
    "XLI": ("Industrial Select Sector", "sector"),
    "XLP": ("Consumer Staples Select Sector", "sector"),
    "XLU": ("Utilities Select Sector", "sector"),
    "XLY": ("Consumer Discretionary Select Sector", "sector"),
    "XLB": ("Materials Select Sector", "sector"),
    "XLRE": ("Real Estate Select Sector", "sector"),
    "XLC": ("Communication Services Select Sector", "sector"),
    "SMH": ("VanEck Semiconductor", "sector"),
    "SOXX": ("iShares Semiconductor", "sector"),
    "IGV": ("iShares Expanded Tech-Software", "sector"),
    "TLT": ("iShares 20+ Year Treasury", "bond"),
    "IEF": ("iShares 7-10 Year Treasury", "bond"),
    "SHY": ("iShares 1-3 Year Treasury", "bond"),
    "SHV": ("iShares Short Treasury", "bond"),
    "SGOV": ("iShares 0-3 Month Treasury [持仓]", "bond"),
    "BND": ("Vanguard Total Bond Market", "bond"),
    "AGG": ("iShares Core US Aggregate Bond", "bond"),
    "LQD": ("iShares Investment Grade Corp Bond", "bond"),
    "HYG": ("iShares High Yield Corp Bond", "bond"),
    "TIP": ("iShares TIPS Bond", "bond"),
    "VTIP": ("Vanguard Short-Term Inflation-Protected Securities", "bond"),
    "GLD": ("SPDR Gold Shares", "alternative"),
    "GLDM": ("SPDR Gold MiniShares [持仓]", "alternative"),
    "IAU": ("iShares Gold Trust", "alternative"),
    "SLV": ("iShares Silver Trust", "alternative"),
    "VNQ": ("Vanguard Real Estate", "alternative"),
    "VXUS": ("Vanguard Total International Stock [持仓]", "international"),
    "VEA": ("Vanguard FTSE Developed Markets", "international"),
    "VWO": ("Vanguard FTSE Emerging Markets", "international"),
    "EFA": ("iShares MSCI EAFE", "international"),
    "EEM": ("iShares MSCI Emerging Markets", "international"),
    "EWY": ("iShares MSCI South Korea [持仓]", "country"),
    "EWJ": ("iShares MSCI Japan", "country"),
}

# 防御资产（短债/债券）：大盘转弱时的资金停泊处，不参与动量排名
DEFENSIVE_ASSETS = ["SGOV", "SHV", "BND", "AGG", "IEF", "TLT"]
# 黄金单独归类：波动与回撤接近股票，不算防御资产
GOLD_ASSETS = ["GLD", "GLDM", "IAU"]
CASH_PROXY = "SGOV"

# ---------------- 当前持仓（用户持仓截图，占比） ----------------
# 账户约 $31,745，其中持仓 94.17%、现金 5.83%。
CURRENT_HOLDINGS: dict[str, float] = {
    "QQQ": 0.6011, "VXUS": 0.1725, "EWY": 0.1200, "GLDM": 0.0340, "SGOV": 0.0141,
}
CURRENT_CASH_WEIGHT = 0.0583
CURRENT_HOLDINGS_FILE = ROOT / "current_holdings.json"


def load_current_holdings() -> dict:
    """网页可编辑的当前持仓；文件缺失或非法时回退到上面的静态默认值。"""
    if CURRENT_HOLDINGS_FILE.exists():
        try:
            data = json.loads(CURRENT_HOLDINGS_FILE.read_text(encoding="utf-8"))
            holdings = {str(t): float(w) for t, w in data["holdings"].items() if float(w) > 0}
            cash = float(data.get("cash_weight", 0.0))
            if 0 <= cash < 1 and holdings and sum(holdings.values()) + cash <= 1 + 1e-9:
                return {"holdings": holdings, "cash_weight": cash}
        except Exception:  # noqa: BLE001
            pass
    return {"holdings": dict(CURRENT_HOLDINGS), "cash_weight": CURRENT_CASH_WEIGHT}


def save_current_holdings(holdings: dict, cash_weight: float) -> None:
    """把网页编辑的持仓写入仓库根，供 GitHub 网页直接修改与版本留存。"""
    CURRENT_HOLDINGS_FILE.write_text(
        json.dumps({"holdings": holdings, "cash_weight": cash_weight},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

# ---------------- 默认回测口径 ----------------
# 与当前账户规模对齐；小额账户对交易成本敏感，默认低换手、少标的、含显式成本。
INITIAL_CAPITAL = 31_745.0
FEE_PER_ORDER = 2.0      # 每只 ETF 的每笔成交（买或卖），USD
COMMISSION = 0.0         # 额外按金额收取的佣金；默认不与固定手续费重复叠加
SLIPPAGE = 0.001         # 单边 0.1%
BENCHMARK = "QQQ"        # 基准：账户当前第一大持仓
RISK_FREE = 0.0          # 无风险利率（年化）

TOP_N = 4
REBALANCE_FREQ = "2W"    # "2W" 双周 / "ME" 月末
MOMENTUM_LOOKBACK = 126  # 6 个月
MOMENTUM_SKIP = 21       # 跳过最近 1 个月
LONG_MOMENTUM = 252      # 12 个月
VOL_LOOKBACK = 63        # 3 个月波动率
MA_WINDOW = 200          # 长期趋势线
MAX_WEIGHT = 0.35        # 单标的上限
WEIGHTING = "inverse_vol"

REBALANCE_LABELS = {"2W": "双周调仓（每两周最后一个交易日）", "ME": "月度调仓（每月最后一个交易日）"}
