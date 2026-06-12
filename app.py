import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
import plotly.graph_objects as go
from textblob import TextBlob
import sys
import subprocess
import re
import requests
from bs4 import BeautifulSoup

def install_packages():
    packages = ['yfinance', 'textblob', 'plotly', 'scikit-learn', 'beautifulsoup4', 'requests']
    for package in packages:
        try:
            if package == 'scikit-learn':
                __import__('sklearn')
            elif package == 'beautifulsoup4':
                __import__('bs4')
            else:
                __import__(package)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

install_packages()

# ─────────────────────────────────────────────────────────────────────────────
# COUNTRY / MARKET CONFIGURATION
# Only: India, USA, and Major Global Stocks
# ─────────────────────────────────────────────────────────────────────────────
COUNTRY_CONFIG = {
    # ── India ──────────────────────────────────────────────────────────────
    '1': {
        'name': 'India',
        'flag': '🇮🇳',
        'currency': '₹',
        'currency_code': 'INR',
        'exchange': 'NSE/BSE',
        'news_region': 'IN',
        'news_lang': 'en-IN',
        'suffix': '.NS',
        'symbol_map': {
            # ── Nifty 50 / Large Cap ──────────────────────────────────────
            'tcs': 'TCS.NS',
            'reliance': 'RELIANCE.NS',
            'infy': 'INFY.NS',
            'infosys': 'INFY.NS',
            'hdfc': 'HDFCBANK.NS',
            'hdfcbank': 'HDFCBANK.NS',
            'icici': 'ICICIBANK.NS',
            'icicibank': 'ICICIBANK.NS',
            'sbin': 'SBIN.NS',
            'statebank': 'SBIN.NS',
            'bhartiairtel': 'BHARTIARTL.NS',
            'airtel': 'BHARTIARTL.NS',
            'itc': 'ITC.NS',
            'wipro': 'WIPRO.NS',
            'hcl': 'HCLTECH.NS',
            'hcltech': 'HCLTECH.NS',
            'bajajfinance': 'BAJFINANCE.NS',
            'bajfinance': 'BAJFINANCE.NS',
            'maruti': 'MARUTI.NS',
            'marutisuzuki': 'MARUTI.NS',
            'titan': 'TITAN.NS',
            'asianpaint': 'ASIANPAINT.NS',
            'asianpaints': 'ASIANPAINT.NS',
            'adani': 'ADANIENT.NS',
            'adanient': 'ADANIENT.NS',
            'ongc': 'ONGC.NS',
            'ntpc': 'NTPC.NS',
            'powergrid': 'POWERGRID.NS',
            'ltim': 'LTIM.NS',
            'techm': 'TECHM.NS',
            'techmahindra': 'TECHM.NS',
            'sunpharma': 'SUNPHARMA.NS',
            'drreddy': 'DRREDDY.NS',
            'cipla': 'CIPLA.NS',
            'tatamotors': 'TATAMOTORS.NS',
            'tatasteel': 'TATASTEEL.NS',
            'm&m': 'M&M.NS',
            'mahindra': 'M&M.NS',
            'bajaj-auto': 'BAJAJ-AUTO.NS',
            'bajajauto': 'BAJAJ-AUTO.NS',
            'indusindbk': 'INDUSINDBK.NS',
            'indusindbank': 'INDUSINDBK.NS',
            'kotakbank': 'KOTAKBANK.NS',
            'kotak': 'KOTAKBANK.NS',
            'axisbank': 'AXISBANK.NS',
            'axis': 'AXISBANK.NS',
            'ultracemco': 'ULTRACEMCO.NS',
            'ultratech': 'ULTRACEMCO.NS',
            'nestleind': 'NESTLEIND.NS',
            'nestle': 'NESTLEIND.NS',
            'hindalco': 'HINDALCO.NS',
            'jswsteel': 'JSWSTEEL.NS',
            'britannia': 'BRITANNIA.NS',
            'divislab': 'DIVISLAB.NS',
            'apollohosp': 'APOLLOHOSP.NS',
            'apollo': 'APOLLOHOSP.NS',
            'adaniports': 'ADANIPORTS.NS',
            'coal': 'COALINDIA.NS',
            'coalindia': 'COALINDIA.NS',
            'bpcl': 'BPCL.NS',
            'ioc': 'IOC.NS',
            'grasim': 'GRASIM.NS',
            'eichermot': 'EICHERMOT.NS',
            'eicher': 'EICHERMOT.NS',
            'heromotoco': 'HEROMOTOCO.NS',
            'hero': 'HEROMOTOCO.NS',
            'shreecem': 'SHREECEM.NS',
            'shreecemnt': 'SHREECEM.NS',
            'upl': 'UPL.NS',
            'ltts': 'LTTS.NS',
            'pidilitind': 'PIDILITIND.NS',
            'pidilite': 'PIDILITIND.NS',
            'dmart': 'DMART.NS',
            'avenuesuper': 'DMART.NS',
            'siemens': 'SIEMENS.NS',
            'boschltd': 'BOSCHLTD.NS',
            'bosch': 'BOSCHLTD.NS',
            'dabur': 'DABUR.NS',
            'godrejcp': 'GODREJCP.NS',
            'godrej': 'GODREJCP.NS',
            'marico': 'MARICO.NS',
            'havells': 'HAVELLS.NS',
            'hul': 'HINDUNILVR.NS',
            'hindunilvr': 'HINDUNILVR.NS',
            'hindustan': 'HINDUNILVR.NS',
            'vedanta': 'VEDL.NS',
            'vedl': 'VEDL.NS',
            'zee': 'ZEEL.NS',
            'zeel': 'ZEEL.NS',
            'motherson': 'MOTHERSON.NS',
            # ── Banking & Finance ─────────────────────────────────────────
            'pnb': 'PNB.NS',
            'punjabbank': 'PNB.NS',
            'bankbaroda': 'BANKBARODA.NS',
            'bob': 'BANKBARODA.NS',
            'canarabank': 'CANBK.NS',
            'canbk': 'CANBK.NS',
            'idfcfirst': 'IDFCFIRSTB.NS',
            'idfcfirstb': 'IDFCFIRSTB.NS',
            'rbl': 'RBLBANK.NS',
            'rblbank': 'RBLBANK.NS',
            'federalbank': 'FEDERALBNK.NS',
            'federalbnk': 'FEDERALBNK.NS',
            'bajajfinsv': 'BAJAJFINSV.NS',
            'bajajfinserv': 'BAJAJFINSV.NS',
            'muthootfin': 'MUTHOOTFIN.NS',
            'muthoot': 'MUTHOOTFIN.NS',
            'cholafin': 'CHOLAFIN.NS',
            'hdfclife': 'HDFCLIFE.NS',
            'sbilife': 'SBILIFE.NS',
            'icicilombard': 'ICICIGI.NS',
            'icicigi': 'ICICIGI.NS',
            'starhealth': 'STARHEALTH.NS',
            'lichousing': 'LICHSGFIN.NS',
            'lichsgfin': 'LICHSGFIN.NS',
            # ── IT / Technology ───────────────────────────────────────────
            'mphasis': 'MPHASIS.NS',
            'persistent': 'PERSISTENT.NS',
            'coforge': 'COFORGE.NS',
            'kpit': 'KPITTECH.NS',
            'kpittech': 'KPITTECH.NS',
            'tataelxsi': 'TATAELXSI.NS',
            'zensar': 'ZENSARTECH.NS',
            'zensartech': 'ZENSARTECH.NS',
            'hexaware': 'HEXAWARE.NS',
            'firstsource': 'FSL.NS',
            'fsl': 'FSL.NS',
            'rategain': 'RATEGAIN.NS',
            'naukri': 'NAUKRI.NS',
            'infoedge': 'NAUKRI.NS',
            'indiamart': 'INDIAMART.NS',
            'justdial': 'JUSTDIAL.NS',
            'zomato': 'ZOMATO.NS',
            'paytm': 'PAYTM.NS',
            'nykaa': 'NYKAA.NS',
            'policybazaar': 'POLICYBZR.NS',
            'policybzr': 'POLICYBZR.NS',
            'delhivery': 'DELHIVERY.NS',
            # ── Pharma & Healthcare ───────────────────────────────────────
            'lupin': 'LUPIN.NS',
            'auropharma': 'AUROPHARMA.NS',
            'alkem': 'ALKEM.NS',
            'torntpharm': 'TORNTPHARM.NS',
            'torrent': 'TORNTPHARM.NS',
            'glaxo': 'GLAXO.NS',
            'pfizer': 'PFIZER.NS',
            'abbottindia': 'ABBOTINDIA.NS',
            'abbotindia': 'ABBOTINDIA.NS',
            'laurus': 'LAURUSLABS.NS',
            'lauruslabs': 'LAURUSLABS.NS',
            'granules': 'GRANULES.NS',
            'glenmark': 'GLENMARK.NS',
            'ipcalab': 'IPCALAB.NS',
            'ipca': 'IPCALAB.NS',
            'maxhealth': 'MAXHEALTH.NS',
            'fortis': 'FORTIS.NS',
            'narayanha': 'NH.NS',
            'nh': 'NH.NS',
            'metropolis': 'METROPOLIS.NS',
            # ── Auto & EV ─────────────────────────────────────────────────
            'tatapower': 'TATAPOWER.NS',
            'cummins': 'CUMMINSIND.NS',
            'cumminsind': 'CUMMINSIND.NS',
            'ashokley': 'ASHOKLEY.NS',
            'ashok': 'ASHOKLEY.NS',
            'tvs': 'TVSMOTOR.NS',
            'tvsmotor': 'TVSMOTOR.NS',
            'exide': 'EXIDEIND.NS',
            'exideind': 'EXIDEIND.NS',
            'balkrisind': 'BALKRISIND.NS',
            'balkrish': 'BALKRISIND.NS',
            'mrf': 'MRF.NS',
            'apollotyre': 'APOLLOTYRE.NS',
            'ola': 'OLAELEC.NS',
            'olaelec': 'OLAELEC.NS',
            # ── Energy & Infrastructure ───────────────────────────────────
            'adanigreen': 'ADANIGREEN.NS',
            'adanipower': 'ADANIPOWER.NS',
            'adanitrans': 'ADANITRANS.NS',
            'adaniwilmar': 'ADANIWILMAR.NS',
            'torntpower': 'TORNTPOWER.NS',
            'jspl': 'JINDALSTEL.NS',
            'jindalstel': 'JINDALSTEL.NS',
            'sail': 'SAIL.NS',
            'nmdc': 'NMDC.NS',
            'hpcl': 'HINDPETRO.NS',
            'hindpetro': 'HINDPETRO.NS',
            'mrpl': 'MRPL.NS',
            'gail': 'GAIL.NS',
            'petronet': 'PETRONET.NS',
            'igl': 'IGL.NS',
            'mgl': 'MGL.NS',
            'Gujarat gas': 'GUJGASLTD.NS',
            'gujgasltd': 'GUJGASLTD.NS',
            'cesc': 'CESC.NS',
            'abb india': 'ABB.NS',
            'lnt': 'LT.NS',
            'lt': 'LT.NS',
            'larsen': 'LT.NS',
            'irfc': 'IRFC.NS',
            'rvnl': 'RVNL.NS',
            'ircon': 'IRCON.NS',
            'rites': 'RITES.NS',
            'hudco': 'HUDCO.NS',
            # ── Consumer / FMCG ───────────────────────────────────────────
            'emami': 'EMAMILTD.NS',
            'emamiltd': 'EMAMILTD.NS',
            'colpal': 'COLPAL.NS',
            'colgate': 'COLPAL.NS',
            'jyothylab': 'JYOTHYLAB.NS',
            'radico': 'RADICO.NS',
            'unitedspirits': 'MCDOWELL-N.NS',
            'mcdowells': 'MCDOWELL-N.NS',
            'vbl': 'VBL.NS',
            'tataconsum': 'TATACONSUM.NS',
            'tataconsumer': 'TATACONSUM.NS',
            'varunbev': 'VBL.NS',
            # ── Cement / Realty ───────────────────────────────────────────
            'accltd': 'ACC.NS',
            'acc': 'ACC.NS',
            'ambujacement': 'AMBUJACEM.NS',
            'ambujacem': 'AMBUJACEM.NS',
            'dalmia': 'DALBHARAT.NS',
            'dalbharat': 'DALBHARAT.NS',
            'jkcement': 'JKCEMENT.NS',
            'prestige': 'PRESTIGE.NS',
            'godrejprop': 'GODREJPROP.NS',
            'dlf': 'DLF.NS',
            'oberoireal': 'OBEROIRLTY.NS',
            'oberoirlty': 'OBEROIRLTY.NS',
            'brigade': 'BRIGADE.NS',
            'sobha': 'SOBHA.NS',
            'phoenixmills': 'PHOENIXLTD.NS',
            'phoenixltd': 'PHOENIXLTD.NS',
            # ── Indices (traded via ETFs on NSE) ──────────────────────────
            'nifty': '^NSEI',
            'nifty50': '^NSEI',
            'sensex': '^BSESN',
            'banknifty': '^NSEBANK',
            'niftyit': '^CNXIT',
            'niftypharma': '^CNXPHARMA',
        }
    },

    # ── USA ────────────────────────────────────────────────────────────────
    '2': {
        'name': 'USA',
        'flag': '🇺🇸',
        'currency': '$',
        'currency_code': 'USD',
        'exchange': 'NYSE/NASDAQ',
        'news_region': 'US',
        'news_lang': 'en-US',
        'suffix': '',
        'symbol_map': {
            # ── Technology ────────────────────────────────────────────────
            'apple': 'AAPL',
            'aapl': 'AAPL',
            'microsoft': 'MSFT',
            'msft': 'MSFT',
            'google': 'GOOGL',
            'alphabet': 'GOOGL',
            'googl': 'GOOGL',
            'goog': 'GOOG',
            'amazon': 'AMZN',
            'amzn': 'AMZN',
            'meta': 'META',
            'facebook': 'META',
            'nvidia': 'NVDA',
            'nvda': 'NVDA',
            'tesla': 'TSLA',
            'tsla': 'TSLA',
            'netflix': 'NFLX',
            'nflx': 'NFLX',
            'amd': 'AMD',
            'intel': 'INTC',
            'intc': 'INTC',
            'salesforce': 'CRM',
            'crm': 'CRM',
            'oracle': 'ORCL',
            'orcl': 'ORCL',
            'ibm': 'IBM',
            'qualcomm': 'QCOM',
            'qcom': 'QCOM',
            'adobe': 'ADBE',
            'adbe': 'ADBE',
            'paypal': 'PYPL',
            'pypl': 'PYPL',
            'snowflake': 'SNOW',
            'snow': 'SNOW',
            'uber': 'UBER',
            'lyft': 'LYFT',
            'airbnb': 'ABNB',
            'abnb': 'ABNB',
            'palantir': 'PLTR',
            'pltr': 'PLTR',
            'zoom': 'ZM',
            'zm': 'ZM',
            'spotify': 'SPOT',
            'spot': 'SPOT',
            'twitter': 'X',
            'x': 'X',
            'arm': 'ARM',
            'armintel': 'ARM',
            'broadcom': 'AVGO',
            'avgo': 'AVGO',
            'txn': 'TXN',
            'texasinstruments': 'TXN',
            'micron': 'MU',
            'mu': 'MU',
            'amat': 'AMAT',
            'appliedmaterials': 'AMAT',
            'klac': 'KLAC',
            'lam': 'LRCX',
            'lrcx': 'LRCX',
            'servicenow': 'NOW',
            'now': 'NOW',
            'workday': 'WDAY',
            'wday': 'WDAY',
            'crowdstrike': 'CRWD',
            'crwd': 'CRWD',
            'fortinet': 'FTNT',
            'ftnt': 'FTNT',
            'palo alto': 'PANW',
            'panw': 'PANW',
            'datadog': 'DDOG',
            'ddog': 'DDOG',
            'mongodb': 'MDB',
            'mdb': 'MDB',
            'shopify': 'SHOP',
            'shop': 'SHOP',
            'square': 'SQ',
            'sq': 'SQ',
            'block': 'SQ',
            'robinhood': 'HOOD',
            'hood': 'HOOD',
            'coinbase': 'COIN',
            'coin': 'COIN',
            'roblox': 'RBLX',
            'rblx': 'RBLX',
            'unity': 'U',
            'u': 'U',
            'doordash': 'DASH',
            'dash': 'DASH',
            'instacart': 'CART',
            'cart': 'CART',
            'nubank': 'NU',
            'nu': 'NU',
            # ── Finance ───────────────────────────────────────────────────
            'jpmorgan': 'JPM',
            'jpm': 'JPM',
            'bankofamerica': 'BAC',
            'bac': 'BAC',
            'goldmansachs': 'GS',
            'gs': 'GS',
            'morganstanley': 'MS',
            'ms': 'MS',
            'visa': 'V',
            'v': 'V',
            'mastercard': 'MA',
            'ma': 'MA',
            'americanexpress': 'AXP',
            'amex': 'AXP',
            'axp': 'AXP',
            'berkshire': 'BRK-B',
            'brkb': 'BRK-B',
            'brka': 'BRK-A',
            'wellsfargo': 'WFC',
            'wfc': 'WFC',
            'citigroup': 'C',
            'citi': 'C',
            'blackrock': 'BLK',
            'blk': 'BLK',
            'charlesschwab': 'SCHW',
            'schw': 'SCHW',
            'fidelity': 'FNF',
            'fnf': 'FNF',
            'moodys': 'MCO',
            'mco': 'MCO',
            'sp global': 'SPGI',
            'spgi': 'SPGI',
            'intercontinental': 'ICE',
            'ice': 'ICE',
            'cme': 'CME',
            'nymex': 'CME',
            'cboe': 'CBOE',
            'nasdaq inc': 'NDAQ',
            'ndaq': 'NDAQ',
            'affirm': 'AFRM',
            'afrm': 'AFRM',
            'sofi': 'SOFI',
            'stripe': 'STRP',
            # ── Healthcare ────────────────────────────────────────────────
            'johnson': 'JNJ',
            'jnj': 'JNJ',
            'pfizer': 'PFE',
            'pfe': 'PFE',
            'unitedhealth': 'UNH',
            'unh': 'UNH',
            'abbvie': 'ABBV',
            'abbv': 'ABBV',
            'merck': 'MRK',
            'mrk': 'MRK',
            'moderna': 'MRNA',
            'mrna': 'MRNA',
            'eli lilly': 'LLY',
            'lilly': 'LLY',
            'lly': 'LLY',
            'amgen': 'AMGN',
            'amgn': 'AMGN',
            'gilead': 'GILD',
            'gild': 'GILD',
            'biogen': 'BIIB',
            'biib': 'BIIB',
            'regeneron': 'REGN',
            'regn': 'REGN',
            'vertex': 'VRTX',
            'vrtx': 'VRTX',
            'bristol': 'BMY',
            'bmy': 'BMY',
            'astrazeneca us': 'AZN',
            'azn': 'AZN',
            'medtronic': 'MDT',
            'mdt': 'MDT',
            'stryker': 'SYK',
            'syk': 'SYK',
            'edwards': 'EW',
            'ew': 'EW',
            'intuitive': 'ISRG',
            'isrg': 'ISRG',
            'bectondickinson': 'BDX',
            'bdx': 'BDX',
            'baxter': 'BAX',
            'bax': 'BAX',
            'cvs': 'CVS',
            'humana': 'HUM',
            'hum': 'HUM',
            'cigna': 'CI',
            'ci': 'CI',
            'centene': 'CNC',
            'cnc': 'CNC',
            'anthem': 'ELV',
            'elv': 'ELV',
            'hca': 'HCA',
            'danaher': 'DHR',
            'dhr': 'DHR',
            'thermo': 'TMO',
            'tmo': 'TMO',
            'illumina': 'ILMN',
            'ilmn': 'ILMN',
            'iqvia': 'IQV',
            'iqv': 'IQV',
            # ── Consumer ──────────────────────────────────────────────────
            'walmart': 'WMT',
            'wmt': 'WMT',
            'cocacola': 'KO',
            'coke': 'KO',
            'ko': 'KO',
            'pepsi': 'PEP',
            'pepsico': 'PEP',
            'pep': 'PEP',
            'mcdonalds': 'MCD',
            'mcd': 'MCD',
            'starbucks': 'SBUX',
            'sbux': 'SBUX',
            'nike': 'NKE',
            'nke': 'NKE',
            'disney': 'DIS',
            'dis': 'DIS',
            'procter': 'PG',
            'pg': 'PG',
            'target': 'TGT',
            'tgt': 'TGT',
            'costco': 'COST',
            'cost': 'COST',
            'home depot': 'HD',
            'hd': 'HD',
            'lowes': 'LOW',
            'low': 'LOW',
            'tjx': 'TJX',
            'ross': 'ROST',
            'rost': 'ROST',
            'colgate': 'CL',
            'cl': 'CL',
            'kimberly': 'KMB',
            'kmb': 'KMB',
            'general mills': 'GIS',
            'gis': 'GIS',
            'kellogs': 'K',
            'kraft': 'KHC',
            'khc': 'KHC',
            'mondelez': 'MDLZ',
            'mdlz': 'MDLZ',
            'estee': 'EL',
            'el': 'EL',
            'tapestry': 'TPR',
            'tpr': 'TPR',
            'vf': 'VFC',
            'vfc': 'VFC',
            'capri': 'CPRI',
            'cpri': 'CPRI',
            'gap': 'GPS',
            'gps': 'GPS',
            'lululemon': 'LULU',
            'lulu': 'LULU',
            'ralph lauren': 'RL',
            'rl': 'RL',
            'expedia': 'EXPE',
            'expe': 'EXPE',
            'booking': 'BKNG',
            'bkng': 'BKNG',
            'marriott': 'MAR',
            'mar': 'MAR',
            'hilton': 'HLT',
            'hlt': 'HLT',
            'mgm': 'MGM',
            'wynn': 'WYNN',
            'las vegas': 'LVS',
            'lvs': 'LVS',
            # ── Energy ────────────────────────────────────────────────────
            'exxon': 'XOM',
            'xom': 'XOM',
            'chevron': 'CVX',
            'cvx': 'CVX',
            'conocophillips': 'COP',
            'cop': 'COP',
            'eog': 'EOG',
            'pioneer': 'PXD',
            'pxd': 'PXD',
            'slb': 'SLB',
            'schlumberger': 'SLB',
            'halliburton': 'HAL',
            'hal': 'HAL',
            'baker hughes': 'BKR',
            'bkr': 'BKR',
            'valero': 'VLO',
            'vlo': 'VLO',
            'marathon': 'MPC',
            'mpc': 'MPC',
            'phillips66': 'PSX',
            'psx': 'PSX',
            'williams': 'WMB',
            'wmb': 'WMB',
            'kinder': 'KMI',
            'kmi': 'KMI',
            'nextera': 'NEE',
            'nee': 'NEE',
            'duke': 'DUK',
            'duk': 'DUK',
            'dominion': 'D',
            'd': 'D',
            'southern': 'SO',
            'so': 'SO',
            # ── Industrial / Aerospace ────────────────────────────────────
            'boeing': 'BA',
            'ba': 'BA',
            'caterpillar': 'CAT',
            'cat': 'CAT',
            'ge': 'GE',
            'generalelectric': 'GE',
            'ford': 'F',
            'f': 'F',
            'gm': 'GM',
            'generalmotors': 'GM',
            'spacex': 'SPCE',
            'spce': 'SPCE',
            'lockheed': 'LMT',
            'lmt': 'LMT',
            'raytheon': 'RTX',
            'rtx': 'RTX',
            'northrop': 'NOC',
            'noc': 'NOC',
            'honewell': 'HON',
            'hon': 'HON',
            'deere': 'DE',
            'de': 'DE',
            'emerson': 'EMR',
            'emr': 'EMR',
            'parker': 'PH',
            'ph': 'PH',
            'illinois': 'ITW',
            'itw': 'ITW',
            'eaton': 'ETN',
            'etn': 'ETN',
            'dover': 'DOV',
            'dov': 'DOV',
            'ups': 'UPS',
            'fedex': 'FDX',
            'fdx': 'FDX',
            'roper': 'ROP',
            'rop': 'ROP',
            '3m': 'MMM',
            'mmm': 'MMM',
            # ── Real Estate ───────────────────────────────────────────────
            'americantower': 'AMT',
            'amt': 'AMT',
            'prologis': 'PLD',
            'pld': 'PLD',
            'equinix': 'EQIX',
            'eqix': 'EQIX',
            'crowncas': 'CCI',
            'cci': 'CCI',
            'simon': 'SPG',
            'spg': 'SPG',
            # ── Indices / ETFs ────────────────────────────────────────────
            's&p500': 'SPY',
            'spy': 'SPY',
            'nasdaq etf': 'QQQ',
            'qqq': 'QQQ',
            'dia': 'DIA',
            'dowjones': 'DIA',
            'iwm': 'IWM',
            'vti': 'VTI',
            'voo': 'VOO',
            'schd': 'SCHD',
            'vug': 'VUG',
            'xlk': 'XLK',
            'xlf': 'XLF',
            'xle': 'XLE',
            'xlv': 'XLV',
            'xli': 'XLI',
            'xly': 'XLY',
            'xlp': 'XLP',
            'xlre': 'XLRE',
            'arkk': 'ARKK',
            'arkg': 'ARKG',
            'arkw': 'ARKW',
            'gld': 'GLD',
            'slv': 'SLV',
            'gldm': 'GLDM',
            'uso': 'USO',
            'tlt': 'TLT',
            'hyg': 'HYG',
            'agg': 'AGG',
            'bnd': 'BND',
            # ── Crypto (USD pairs) ────────────────────────────────────────
            'bitcoin': 'BTC-USD',
            'btc': 'BTC-USD',
            'ethereum': 'ETH-USD',
            'eth': 'ETH-USD',
            'bnb': 'BNB-USD',
            'solana': 'SOL-USD',
            'sol': 'SOL-USD',
            'xrp': 'XRP-USD',
            'cardano': 'ADA-USD',
            'ada': 'ADA-USD',
            'dogecoin': 'DOGE-USD',
            'doge': 'DOGE-USD',
            'polygon': 'MATIC-USD',
            'matic': 'MATIC-USD',
            'avalanche': 'AVAX-USD',
            'avax': 'AVAX-USD',
            'chainlink': 'LINK-USD',
            'link': 'LINK-USD',
        }
    },

    # ── Major Global Stocks ────────────────────────────────────────────────
    '3': {
        'name': 'Major Global Stocks',
        'flag': '🌍',
        'currency': '$',
        'currency_code': 'USD',
        'exchange': 'Global (ADR/Direct)',
        'news_region': 'US',
        'news_lang': 'en-US',
        'suffix': '',
        'symbol_map': {
            # ── Semiconductors ────────────────────────────────────────────
            'tsmc': 'TSM',
            'tsm': 'TSM',
            'asml': 'ASML',
            'samsung': '005930.KS',
            'samsung adr': 'SSNLF',
            'ssnlf': 'SSNLF',
            'sk hynix': '000660.KS',
            # ── European Mega-Caps (US-listed ADRs) ───────────────────────
            'novartis': 'NVS',
            'nvs': 'NVS',
            'roche': 'RHHBY',
            'rhhby': 'RHHBY',
            'nestle': 'NSRGY',
            'nsrgy': 'NSRGY',
            'ubs': 'UBS',
            'credit suisse': 'CS',
            'totalenergies': 'TTE',
            'tte': 'TTE',
            'sap': 'SAP',
            'airbus': 'EADSY',
            'eadsy': 'EADSY',
            'astrazeneca': 'AZN',
            'azn': 'AZN',
            'shell': 'SHEL',
            'shel': 'SHEL',
            'bp': 'BP',
            'unilever': 'UL',
            'ul': 'UL',
            'lvmh': 'LVMUY',
            'lvmuy': 'LVMUY',
            'hermes adr': 'HESAY',
            'hesay': 'HESAY',
            'loreal adr': 'LRLCY',
            'lrlcy': 'LRLCY',
            'siemens adr': 'SIEGY',
            'siegy': 'SIEGY',
            'volkswagen adr': 'VWAGY',
            'vwagy': 'VWAGY',
            'bmw adr': 'BMWYY',
            'bmwyy': 'BMWYY',
            'mercedes adr': 'MBGYY',
            'mbgyy': 'MBGYY',
            'allianz adr': 'AZSEY',
            'azsey': 'AZSEY',
            'bayer adr': 'BAYRY',
            'bayry': 'BAYRY',
            'basf adr': 'BASFY',
            'basfy': 'BASFY',
            'deutsche bank adr': 'DB',
            'db': 'DB',
            'bnp adr': 'BNPQY',
            'bnpqy': 'BNPQY',
            'societe': 'SCGLY',
            'scgly': 'SCGLY',
            'hsbc': 'HSBC',
            'hsba': 'HSBC',
            'barclays': 'BCS',
            'bcs': 'BCS',
            'lloyds': 'LYG',
            'lyg': 'LYG',
            'vodafone': 'VOD',
            'vod': 'VOD',
            'diageo': 'DEO',
            'deo': 'DEO',
            'gsk': 'GSK',
            'glaxo us': 'GSK',
            'rolls royce adr': 'RYCEY',
            'rycey': 'RYCEY',
            'richemont': 'CFRUY',
            'cfruy': 'CFRUY',
            # ── Japanese (US-listed) ──────────────────────────────────────
            'toyota': 'TM',
            'tm': 'TM',
            'sony': 'SONY',
            'sony corp': 'SONY',
            'softbank': 'SFTBY',
            'sftby': 'SFTBY',
            'nintendo': 'NTDOY',
            'ntdoy': 'NTDOY',
            'honda': 'HMC',
            'hmc': 'HMC',
            'panasonic': 'PCRFY',
            'pcrfy': 'PCRFY',
            'hitachi': 'HTHIY',
            'hthiy': 'HTHIY',
            'canon': 'CAJ',
            'caj': 'CAJ',
            'ntt': 'NTTYY',
            'nttyy': 'NTTYY',
            'keyence': 'KYCCF',
            'kyccf': 'KYCCF',
            'fanuc': 'FANUY',
            'fanuy': 'FANUY',
            'mufg': 'MUFG',
            'mizuho': 'MFG',
            'mfg': 'MFG',
            'recruit': 'RCRUY',
            'rcruy': 'RCRUY',
            # ── Chinese (US-listed ADRs / HK) ─────────────────────────────
            'alibaba': 'BABA',
            'baba': 'BABA',
            'tencent': 'TCEHY',
            'tcehy': 'TCEHY',
            '0700 hk': '0700.HK',
            'jd': 'JD',
            'jdcom': 'JD',
            'baidu': 'BIDU',
            'bidu': 'BIDU',
            'netease': 'NTES',
            'ntes': 'NTES',
            'pinduoduo': 'PDD',
            'pdd': 'PDD',
            'nio': 'NIO',
            'xpeng': 'XPEV',
            'xpev': 'XPEV',
            'li auto': 'LI',
            'li': 'LI',
            'byd': 'BYDDY',
            'byddy': 'BYDDY',
            'meituan': 'MPNGF',
            'mpngf': 'MPNGF',
            'xiaomi': 'XIACF',
            'xiacf': 'XIACF',
            'didi': 'DIDIY',
            'didiy': 'DIDIY',
            'beike': 'BEKE',
            'beke': 'BEKE',
            'iqiyi': 'IQ',
            'iq': 'IQ',
            'trip': 'TCOM',
            'ctrip': 'TCOM',
            'tcom': 'TCOM',
            'sinopec': 'SNP',
            'snp': 'SNP',
            'petrochina': 'PTR',
            'ptr': 'PTR',
            'icbc': '1398.HK',
            'ccb': '0939.HK',
            # ── Australian (US-listed / ASX) ──────────────────────────────
            'bhp': 'BHP',
            'rio tinto': 'RIO',
            'rio': 'RIO',
            'csl adr': 'CSLLY',
            'cslly': 'CSLLY',
            'macquarie adr': 'MQBKY',
            'mqbky': 'MQBKY',
            'woodside adr': 'WDS',
            'wds': 'WDS',
            'telstra adr': 'TLSYY',
            'tlsyy': 'TLSYY',
            # ── Korean (US-listed / KRX) ──────────────────────────────────
            'lg electronics': 'LGORF',
            'lgorf': 'LGORF',
            'hyundai': 'HYMTF',
            'hymtf': 'HYMTF',
            'kia': 'KIMTF',
            'posco': 'PKX',
            'pkx': 'PKX',
            'kb financial': 'KB',
            'kb': 'KB',
            'shinhan': 'SHG',
            'shg': 'SHG',
            # ── Latin American ────────────────────────────────────────────
            'mercadolibre': 'MELI',
            'meli': 'MELI',
            'nubank': 'NU',
            'nu': 'NU',
            'petrobras': 'PBR',
            'pbr': 'PBR',
            'vale': 'VALE',
            'ambev': 'ABEV',
            'abev': 'ABEV',
            'itau': 'ITUB',
            'itub': 'ITUB',
            'bradesco': 'BBD',
            'bbd': 'BBD',
            # ── Canadian (US-listed) ───────────────────────────────────────
            'shopify us': 'SHOP',
            'barrick': 'GOLD',
            'gold': 'GOLD',
            'agnico': 'AEM',
            'aem': 'AEM',
            'brookfield': 'BAM',
            'bam': 'BAM',
            'enbridge us': 'ENB',
            'enb': 'ENB',
            'nutrien': 'NTR',
            'ntr': 'NTR',
            # ── Global ETFs / Indices ─────────────────────────────────────
            'vxus': 'VXUS',
            'eem': 'EEM',
            'vwo': 'VWO',
            'ewj': 'EWJ',
            'fxi': 'FXI',
            'inda': 'INDA',
            'ewd': 'EWD',
            'ewg': 'EWG',
            'ewu': 'EWU',
            'ewa': 'EWA',
            'ewz': 'EWZ',
            'ewy': 'EWY',
            'mchi': 'MCHI',
            'kweb': 'KWEB',
            'gxc': 'GXC',
            # ── Commodities / Gold ────────────────────────────────────────
            'gold etf': 'GLD',
            'silver': 'SLV',
            'oil': 'USO',
            'oilx': 'XLE',
            'naturalgas': 'UNG',
            'ung': 'UNG',
            'copper': 'CPER',
            'cper': 'CPER',
            'wheat': 'WEAT',
            'weat': 'WEAT',
            'corn': 'CORN',
        }
    },
}

# ─────────────────────────────────────────────────────────────────────────────


class GlobalStockAIPlatform:

    def __init__(self):
        self.country_cfg = None
        self.currency    = '₹'
        self.symbol_map  = {}

    # ── country / symbol resolution ──────────────────────────────────────
    def select_country(self):
        """Interactive country selector. Returns chosen config dict."""
        print("\n" + "="*75)
        print("🌍 SELECT YOUR STOCK MARKET")
        print("="*75)
        for key, cfg in COUNTRY_CONFIG.items():
            print(f"  {key:>2}. {cfg['flag']}  {cfg['name']:<35} ({cfg['exchange']})")
        print("="*75)

        while True:
            choice = input("\nEnter market number: ").strip()
            if choice in COUNTRY_CONFIG:
                cfg = COUNTRY_CONFIG[choice]
                print(f"\n✅ Selected: {cfg['flag']} {cfg['name']} — {cfg['exchange']}")
                return cfg
            print("❌ Invalid choice. Please enter a number from the list.")

    def resolve_symbol(self, user_input, cfg):
        """
        Map a user-friendly name → exchange ticker using the country config.
        Falls back to:
          1. Direct lookup in symbol_map
          2. Append country suffix if input looks like a raw ticker
          3. Return as-is (user may have typed full ticker)
        """
        key = (user_input.strip().lower()
               .replace(' ', '').replace('.', '').replace('_', '').replace('-', ''))

        sm = cfg['symbol_map']

        # direct match
        if key in sm:
            return sm[key]

        # try with suffix stripped
        suffix_clean = cfg['suffix'].lstrip('.')
        if key.endswith(suffix_clean) and suffix_clean:
            bare = key[: -len(suffix_clean)]
            if bare in sm:
                return sm[bare]

        # if user typed something that already contains the suffix
        upper_input = user_input.strip().upper()
        if cfg['suffix'] and upper_input.endswith(cfg['suffix'].upper()):
            return upper_input

        # append suffix
        if cfg['suffix']:
            return upper_input + cfg['suffix']

        return upper_input

    # ── data fetching ─────────────────────────────────────────────────────
    def fetch_data(self, symbol):
        try:
            stock = yf.Ticker(symbol)
            end_date   = datetime.now()
            start_date = end_date - timedelta(days=1825)
            df = stock.history(start=start_date, end=end_date)
            if df.empty or len(df) < 100:
                return None, None, None
            df = df[['Close', 'Volume']].copy()
            df = df.dropna()
            info = stock.info
            try:
                live_price = stock.info.get('currentPrice', df['Close'].iloc[-1])
            except:
                live_price = df['Close'].iloc[-1]
            return df, info, live_price
        except Exception:
            return None, None, None

    # ── technical indicators ──────────────────────────────────────────────
    def calculate_rsi(self, prices, period=14):
        try:
            delta = prices.diff()
            gain  = (delta.where(delta > 0, 0)).rolling(window=period).mean()
            loss  = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
            rs    = gain / loss
            rsi   = 100 - (100 / (1 + rs))
            return rsi.fillna(50)
        except:
            return pd.Series([50] * len(prices), index=prices.index)

    def calculate_macd(self, prices):
        try:
            exp1   = prices.ewm(span=12, adjust=False).mean()
            exp2   = prices.ewm(span=26, adjust=False).mean()
            macd   = exp1 - exp2
            signal = macd.ewm(span=9, adjust=False).mean()
            return macd, signal
        except:
            z = pd.Series([0] * len(prices), index=prices.index)
            return z, z

    # ── feature engineering ───────────────────────────────────────────────
    def create_advanced_features(self, df):
        df = df.copy()
        for lag in range(1, 8):
            df[f'lag_{lag}'] = df['Close'].shift(lag)
        df['rolling_mean_7']  = df['Close'].rolling(window=7).mean()
        df['rolling_mean_14'] = df['Close'].rolling(window=14).mean()
        df['rolling_mean_30'] = df['Close'].rolling(window=30).mean()
        df['volatility_7']    = df['Close'].rolling(window=7).std()
        df['volatility_14']   = df['Close'].rolling(window=14).std()
        df['volatility_30']   = df['Close'].rolling(window=30).std()
        df['rsi']             = self.calculate_rsi(df['Close'])
        macd, signal          = self.calculate_macd(df['Close'])
        df['macd']            = macd
        df['macd_signal']     = signal
        df['macd_diff']       = df['macd'] - df['macd_signal']
        df['volume_ma']       = df['Volume'].rolling(window=10).mean()
        df['volume_ratio']    = df['Volume'] / (df['volume_ma'] + 1e-10)
        df['price_momentum']  = df['Close'].pct_change(periods=5)
        df['price_change']    = df['Close'].diff()
        df = df.dropna()
        return df

    # ── model training ────────────────────────────────────────────────────
    def train_hybrid_model(self, df):
        try:
            df_feat = self.create_advanced_features(df)
            if len(df_feat) < 100:
                return None, None, None, None, None, None

            feature_cols = [c for c in df_feat.columns if c not in ['Close', 'Volume']]
            X = df_feat[feature_cols].values
            y = df_feat['Close'].values

            split_idx = int(len(X) * 0.85)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]

            rf_model = RandomForestRegressor(
                n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
            rf_model.fit(X_train, y_train)

            gb_model = GradientBoostingRegressor(
                n_estimators=150, max_depth=5, learning_rate=0.1, random_state=42)
            gb_model.fit(X_train, y_train)

            rf_pred   = rf_model.predict(X_test)
            gb_pred   = gb_model.predict(X_test)
            ensemble  = (rf_pred + gb_pred) / 2

            rmse     = np.sqrt(mean_squared_error(y_test, ensemble))
            mape     = mean_absolute_percentage_error(y_test, ensemble) * 100
            accuracy = max(0, 100 - mape)

            return rf_model, gb_model, df_feat, rmse, accuracy, feature_cols
        except:
            return None, None, None, None, None, None

    # ── prediction ────────────────────────────────────────────────────────
    def predict_future_hybrid(self, rf_model, gb_model, df_feat, days, feature_cols):
        try:
            predictions  = []
            last_values  = df_feat.iloc[-1:].copy()

            for _ in range(days):
                X_future = last_values[feature_cols].values
                rf_pred  = rf_model.predict(X_future)[0]
                gb_pred  = gb_model.predict(X_future)[0]
                pred     = (rf_pred + gb_pred) / 2
                predictions.append(pred)

                new_row = last_values.copy()
                for lag in range(7, 1, -1):
                    new_row[f'lag_{lag}'] = new_row[f'lag_{lag-1}'].values[0]
                new_row['lag_1'] = pred

                new_row['rolling_mean_7']  = (last_values['rolling_mean_7'].values[0]  * 6  + pred) / 7
                new_row['rolling_mean_14'] = (last_values['rolling_mean_14'].values[0] * 13 + pred) / 14
                new_row['rolling_mean_30'] = (last_values['rolling_mean_30'].values[0] * 29 + pred) / 30

                new_row['volatility_7']    = last_values['volatility_7'].values[0]  * 0.95
                new_row['volatility_14']   = last_values['volatility_14'].values[0] * 0.95
                new_row['volatility_30']   = last_values['volatility_30'].values[0] * 0.95

                new_row['rsi']          = last_values['rsi'].values[0]          * 0.97
                new_row['macd_diff']    = last_values['macd_diff'].values[0]    * 0.92
                new_row['volume_ratio'] = 1.0
                new_row['price_momentum'] = (
                    (pred - last_values['lag_5'].values[0]) /
                    (last_values['lag_5'].values[0] + 1e-10)
                )
                new_row['price_change'] = pred - last_values['lag_1'].values[0]
                last_values = new_row

            return np.array(predictions)
        except:
            return None

    # ── confidence bands ──────────────────────────────────────────────────
    def calculate_confidence_band(self, predictions, rmse):
        upper = predictions + (1.96 * rmse)
        lower = predictions - (1.96 * rmse)
        return upper, lower

    # ── technical signals ─────────────────────────────────────────────────
    def get_technical_signals(self, df_feat):
        current_rsi        = df_feat['rsi'].iloc[-1]
        current_macd_diff  = df_feat['macd_diff'].iloc[-1]
        current_volatility = df_feat['volatility_14'].iloc[-1]
        current_momentum   = df_feat['price_momentum'].iloc[-1]

        rsi_signal = "Neutral"
        if current_rsi > 70:
            rsi_signal = "Overbought"
        elif current_rsi < 30:
            rsi_signal = "Oversold"

        macd_signal  = "Bullish" if current_macd_diff > 0 else "Bearish"
        avg_vol      = df_feat['volatility_14'].mean()

        if current_volatility < avg_vol * 0.8:
            volatility_level = "Low"
        elif current_volatility > avg_vol * 1.2:
            volatility_level = "High"
        else:
            volatility_level = "Moderate"

        if current_momentum > 0.02:
            momentum_signal = "Strong Upward"
        elif current_momentum < -0.02:
            momentum_signal = "Strong Downward"
        else:
            momentum_signal = "Neutral"

        return {
            'rsi': current_rsi, 'rsi_signal': rsi_signal,
            'macd_signal': macd_signal,
            'volatility_level': volatility_level,
            'volatility': current_volatility,
            'momentum': current_momentum,
            'momentum_signal': momentum_signal
        }

    # ── smart decision ────────────────────────────────────────────────────
    def generate_smart_decision(self, current_price, predicted_price,
                                technical_signals, accuracy):
        pct_change = ((predicted_price - current_price) / current_price) * 100
        buy_score  = 0
        sell_score = 0
        reasons    = []

        if pct_change > 3:
            buy_score += 3
            reasons.append(f"✓ Strong upward prediction: +{pct_change:.2f}% expected return")
        elif pct_change > 1:
            buy_score += 1
            reasons.append(f"✓ Modest upward prediction: +{pct_change:.2f}% expected return")
        elif pct_change < -3:
            sell_score += 3
            reasons.append(f"✗ Strong downward prediction: {pct_change:.2f}% expected decline")
        elif pct_change < -1:
            sell_score += 1
            reasons.append(f"✗ Modest downward prediction: {pct_change:.2f}% expected decline")

        if technical_signals['rsi'] < 40:
            buy_score += 2
            reasons.append(f"✓ RSI at {technical_signals['rsi']:.1f} indicates oversold - potential bounce")
        elif technical_signals['rsi'] > 70:
            sell_score += 2
            reasons.append(f"✗ RSI at {technical_signals['rsi']:.1f} indicates overbought condition")
        elif 40 <= technical_signals['rsi'] <= 60:
            buy_score += 1
            reasons.append(f"✓ RSI at {technical_signals['rsi']:.1f} shows healthy neutral zone")

        if technical_signals['macd_signal'] == 'Bullish':
            buy_score += 2
            reasons.append("✓ MACD shows bullish crossover - positive momentum")
        else:
            sell_score += 1
            reasons.append("✗ MACD shows bearish signal - negative momentum")

        if technical_signals['volatility_level'] == 'Low':
            buy_score += 1
            reasons.append("✓ Low volatility indicates stable, predictable movement")
        elif technical_signals['volatility_level'] == 'High':
            sell_score += 1
            reasons.append("✗ High volatility increases risk and uncertainty")

        if technical_signals['momentum_signal'] == 'Strong Upward':
            buy_score += 2
            reasons.append("✓ Strong upward price momentum detected")
        elif technical_signals['momentum_signal'] == 'Strong Downward':
            sell_score += 2
            reasons.append("✗ Strong downward price momentum detected")

        if accuracy > 85:
            buy_score += 1
            reasons.append(f"✓ High model confidence ({accuracy:.1f}%) supports prediction")
        elif accuracy < 70:
            reasons.append(f"⚠ Moderate model confidence ({accuracy:.1f}%) - exercise caution")

        if buy_score > sell_score + 2:
            signal, color, emoji = 'BUY',  'green',  '🟢'
        elif sell_score > buy_score + 2:
            signal, color, emoji = 'SELL', 'red',    '🔴'
        else:
            signal, color, emoji = 'WAIT', 'yellow', '🟡'
            reasons.append("⚖ Mixed signals suggest waiting for clearer trend")

        return signal, pct_change, color, emoji, reasons[:5]

    # ── chart ─────────────────────────────────────────────────────────────
    def plot_professional_forecast(self, df, predictions, days,
                                   current_price, rmse, signal, pct_change, color):
        try:
            cur          = self.currency
            pred_color   = '#00ff00' if predictions[-1] > current_price else '#ff0000'
            last_date    = df.index[-1]
            future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=days)

            historical_window  = min(90, len(df))
            historical_subset  = df['Close'].tail(historical_window)
            upper_band, lower_band = self.calculate_confidence_band(predictions, rmse)

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=historical_subset.index, y=historical_subset.values,
                mode='lines', name='Historical Price',
                line=dict(color='#9D4EDD', width=3),
                hovertemplate=f'<b>Date</b>: %{{x}}<br><b>Price</b>: {cur}%{{y:.2f}}<extra></extra>'
            ))
            fig.add_trace(go.Scatter(
                x=future_dates, y=predictions,
                mode='lines', name='AI Prediction',
                line=dict(color=pred_color, width=3),
                hovertemplate=f'<b>Date</b>: %{{x}}<br><b>Predicted</b>: {cur}%{{y:.2f}}<extra></extra>'
            ))
            fig.add_trace(go.Scatter(
                x=[historical_subset.index[-1], future_dates[0]],
                y=[historical_subset.values[-1], predictions[0]],
                mode='lines', line=dict(color=pred_color, width=3),
                showlegend=False, hoverinfo='skip'
            ))
            fig.add_trace(go.Scatter(
                x=list(future_dates) + list(future_dates[::-1]),
                y=list(upper_band) + list(lower_band[::-1]),
                fill='toself', fillcolor='rgba(100,100,100,0.15)',
                line=dict(color='rgba(255,255,255,0)'),
                name='95% Confidence Band', hoverinfo='skip'
            ))
            fig.add_trace(go.Scatter(
                x=future_dates, y=upper_band, mode='lines',
                name='Upper Bound',
                line=dict(color='rgba(150,150,150,0.4)', width=1, dash='dot'),
                hovertemplate=f'<b>Upper</b>: {cur}%{{y:.2f}}<extra></extra>'
            ))
            fig.add_trace(go.Scatter(
                x=future_dates, y=lower_band, mode='lines',
                name='Lower Bound',
                line=dict(color='rgba(150,150,150,0.4)', width=1, dash='dot'),
                hovertemplate=f'<b>Lower</b>: {cur}%{{y:.2f}}<extra></extra>'
            ))

            signal_emoji = {'BUY': '🟢', 'SELL': '🔴', 'WAIT': '🟡'}
            fig.add_annotation(
                x=future_dates[-1], y=predictions[-1],
                text=f"<b>{signal} {signal_emoji[signal]}</b><br>Expected: {pct_change:+.2f}%",
                showarrow=True, arrowhead=2, arrowsize=1.5, arrowwidth=3,
                arrowcolor=color, ax=60, ay=-60,
                font=dict(size=14, color='white', family='Arial Black'),
                bgcolor='rgba(0,0,0,0.85)', bordercolor=color,
                borderwidth=3, borderpad=10
            )

            fig.update_layout(
                title=dict(
                    text=f'<b>{days}-Day AI Stock Forecast with Confidence Bands</b>',
                    font=dict(size=22, color='white'), x=0.5, xanchor='center'
                ),
                xaxis_title='<b>Date</b>',
                yaxis_title=f'<b>Price ({cur})</b>',
                template='plotly_dark',
                plot_bgcolor='#0d1117', paper_bgcolor='#0d1117',
                font=dict(color='white', size=13),
                hovermode='x unified', showlegend=True,
                legend=dict(bgcolor='rgba(0,0,0,0.7)',
                            bordercolor='gray', borderwidth=2,
                            font=dict(size=11)),
                height=650, margin=dict(l=80, r=80, t=100, b=80)
            )
            fig.show()
        except Exception as e:
            print(f"Chart rendering error: {e}")

    # ── confidence system ─────────────────────────────────────────────────
    def display_confidence_system(self, accuracy, rmse, current_price):
        confidence_score = min(100, max(0, accuracy))
        cur = self.currency

        if confidence_score > 85:
            confidence_level, conf_emoji, conf_desc = "HIGH",     "🟢", "Strong predictive reliability"
        elif confidence_score > 70:
            confidence_level, conf_emoji, conf_desc = "MODERATE", "🟡", "Decent predictive reliability"
        else:
            confidence_level, conf_emoji, conf_desc = "LOW",      "🔴", "Limited predictive reliability"

        error_pct = (rmse / current_price) * 100

        print("\n" + "="*75)
        print("📊 CONFIDENCE SYSTEM - MODEL PERFORMANCE METRICS")
        print("="*75)
        print(f"🎯 Confidence Score: {confidence_score:.2f}% {conf_emoji}")
        print(f"📈 Backtest Accuracy (Last 30 Days): {accuracy:.2f}%")
        print(f"📉 Root Mean Square Error (RMSE): {cur}{rmse:.2f}")
        print(f"📊 Prediction Error Rate: {error_pct:.2f}% of current price")
        print(f"⚡ Confidence Level: {confidence_level} - {conf_desc}")
        print("="*75)

    # ── risk assessment ───────────────────────────────────────────────────
    def display_risk_assessment(self, technical_signals, current_price, predictions, rmse):
        cur               = self.currency
        volatility_level  = technical_signals['volatility_level']
        volatility_value  = technical_signals['volatility']
        max_gain          = max(predictions) - current_price
        max_loss          = current_price - min(predictions)

        if volatility_level == "High":
            risk_level      = "HIGH RISK"
            risk_emoji      = "🔴"
            risk_explanation = "Significant price swings expected - suitable only for experienced traders"
        elif volatility_level == "Low":
            risk_level      = "LOW RISK"
            risk_emoji      = "🟢"
            risk_explanation = "Stable price movement expected - suitable for conservative investors"
        else:
            risk_level      = "MODERATE RISK"
            risk_emoji      = "🟡"
            risk_explanation = "Normal market fluctuations expected - balanced risk-reward"

        print("\n" + "="*75)
        print("⚠️  RISK ASSESSMENT")
        print("="*75)
        print(f"📊 Volatility Level: {volatility_level} (σ = {cur}{volatility_value:.2f})")
        print(f"⚡ Risk Classification: {risk_level} {risk_emoji}")
        print(f"💡 Risk Interpretation: {risk_explanation}")
        print(f"📈 Maximum Potential Gain: {cur}{max_gain:.2f}")
        print(f"📉 Maximum Potential Loss: {cur}{max_loss:.2f}")
        print(f"🎯 Risk-Reward Ratio: {(max_gain/max_loss) if max_loss > 0 else 0:.2f}:1")
        print("="*75)

    # ── smart decision display ────────────────────────────────────────────
    def display_smart_decision(self, signal, reasons, emoji):
        print("\n" + "="*75)
        print("🧠 SMART DECISION - EXPLAINABLE AI RECOMMENDATION")
        print("="*75)
        print(f"\n🎯 RECOMMENDED ACTION: {signal} {emoji}")
        print(f"\n📋 WHY THIS RECOMMENDATION? (Top 5 Factors)")
        for i, reason in enumerate(reasons, 1):
            print(f"   {i}. {reason}")
        print("="*75)

    # ── expected returns ──────────────────────────────────────────────────
    def display_expected_returns(self, current_price, predicted_price, rmse, pct_change):
        cur           = self.currency
        expected_profit = predicted_price - current_price
        lower_profit  = (predicted_price - 1.96 * rmse) - current_price
        upper_profit  = (predicted_price + 1.96 * rmse) - current_price
        lower_bound   = predicted_price - 1.96 * rmse
        upper_bound   = predicted_price + 1.96 * rmse

        print("\n" + "="*75)
        print("💰 EXPECTED RETURNS ANALYSIS")
        print("="*75)
        print(f"📈 Expected Return: {pct_change:+.2f}%")
        print(f"💵 Expected Profit per Share: {cur}{expected_profit:+.2f}")
        print(f"🎯 Best Case Profit (95% confidence): {cur}{upper_profit:+.2f}")
        print(f"⚠️  Worst Case Profit (95% confidence): {cur}{lower_profit:+.2f}")
        print(f"📊 95% Confidence Price Range: {cur}{lower_bound:.2f} - {cur}{upper_bound:.2f}")
        print("="*75)

    # ── prediction table ──────────────────────────────────────────────────
    def display_prediction_table(self, predictions, df, rmse):
        cur           = self.currency
        last_date     = df.index[-1]
        future_dates  = pd.date_range(
            start=last_date + timedelta(days=1), periods=len(predictions))
        current_price = df['Close'].iloc[-1]
        upper_band, lower_band = self.calculate_confidence_band(predictions, rmse)

        print("\n" + "="*75)
        print("📅 DETAILED PREDICTION TABLE")
        print("="*75)

        data = []
        for date, price, upper, lower in zip(
                future_dates, predictions, upper_band, lower_band):
            ret        = ((price - current_price) / current_price) * 100
            conf_range = f"{cur}{lower:.2f} - {cur}{upper:.2f}"
            data.append({
                'Date':              date.strftime('%d-%b-%Y'),
                'Predicted Price':   f'{cur}{price:.2f}',
                'Expected Return':   f'{ret:+.2f}%',
                '95% Confidence Range': conf_range
            })

        df_table = pd.DataFrame(data)
        print(df_table.to_string(index=False))
        print("="*75)

    # ── news helpers ──────────────────────────────────────────────────────
    def clean_text(self, text):
        if not text or not isinstance(text, str):
            return ""
        text = text.strip()
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s\-.,!?\'\":;()\[\]]', '', text)
        return text

    def is_valid_news(self, title):
        if not title or not isinstance(title, str):
            return False
        title = title.strip()
        if len(title) < 20:
            return False
        if title.lower() in ['no title', 'untitled', 'n/a', 'na', 'none', 'null']:
            return False
        if re.match(r'^[\d\s\-.,]+$', title):
            return False
        return True

    def fetch_google_news(self, company_name, cfg):
        """Fetch news adapted to country / region."""
        try:
            region  = cfg.get('news_region', 'US')
            lang    = cfg.get('news_lang',   'en-US')
            query   = company_name.replace('.NS','').replace('_',' ')
            country = cfg['name']
            url     = (
                f"https://news.google.com/rss/search?"
                f"q={query}+stock+{country}"
                f"&hl={lang}&gl={region}&ceid={region}:{lang.split('-')[0]}"
            )
            response = requests.get(url, timeout=10)
            soup     = BeautifulSoup(response.content, 'xml')
            items    = soup.find_all('item', limit=15)
            news_list = []
            for item in items:
                title = item.find('title')
                if title:
                    t = title.text.strip()
                    if self.is_valid_news(t):
                        news_list.append({'title': self.clean_text(t),
                                          'source': 'Google News'})
            return news_list
        except:
            return []

    # ── sentiment analysis ────────────────────────────────────────────────
    def get_news_sentiment_analysis(self, symbol, company_name, cfg):
        try:
            stock    = yf.Ticker(symbol)
            yf_news  = stock.news
            news_list = []

            if yf_news:
                for article in yf_news[:10]:
                    title = article.get('title', '').strip()
                    if self.is_valid_news(title):
                        news_list.append({
                            'title':  self.clean_text(title),
                            'source': article.get('publisher', 'Unknown')
                        })

            news_list.extend(self.fetch_google_news(company_name, cfg))

            seen, unique_news = set(), []
            for news in news_list:
                tl = news['title'].lower()
                if tl not in seen:
                    seen.add(tl)
                    unique_news.append(news)

            if not unique_news:
                print("\n" + "="*75)
                print("📰 NEWS SENTIMENT ANALYSIS")
                print("="*75)
                print("\n⚠️  No recent news available for this stock")
                print("="*75)
                return

            print("\n" + "="*75)
            print("📰 LATEST NEWS SENTIMENT ANALYSIS")
            print("="*75)

            sentiments = []
            displayed  = 0

            for news in unique_news[:5]:
                if displayed >= 5:
                    break
                title  = news['title']
                source = news['source']
                blob   = TextBlob(title)
                score  = blob.sentiment.polarity

                if score > 0.15:
                    label = "Positive"; em = "🟢"; sentiments.append(1)
                elif score < -0.15:
                    label = "Negative"; em = "🔴"; sentiments.append(-1)
                else:
                    label = "Neutral";  em = "🟡"; sentiments.append(0)

                summary = title[:90] + "..." if len(title) > 90 else title
                print(f"\n📌 News {displayed + 1}")
                print(f"   Headline: {title}")
                print(f"   Source: {source}")
                print(f"   Sentiment: {label} {em} (Score: {score:.3f})")
                print(f"   Summary: {summary}")
                displayed += 1

            if sentiments:
                avg_s = np.mean(sentiments)
                pos   = sum(1 for s in sentiments if s == 1)
                neg   = sum(1 for s in sentiments if s == -1)
                neu   = sum(1 for s in sentiments if s == 0)

                print("\n" + "-"*75)
                print("📊 OVERALL NEWS SENTIMENT SUMMARY")
                print("-"*75)
                print(f"   Total News Analyzed: {len(sentiments)}")
                print(f"   Positive News: {pos} 🟢")
                print(f"   Negative News: {neg} 🔴")
                print(f"   Neutral News: {neu} 🟡")
                print(f"   Average Sentiment Score: {avg_s:.3f}")

                if avg_s > 0.25:
                    overall = "🟢 STRONGLY POSITIVE"
                    impact  = "High positive sentiment may drive strong buying interest"
                elif avg_s > 0.05:
                    overall = "🟢 POSITIVE"
                    impact  = "Favorable sentiment may support upward price movement"
                elif avg_s < -0.25:
                    overall = "🔴 STRONGLY NEGATIVE"
                    impact  = "High negative sentiment may trigger significant selling pressure"
                elif avg_s < -0.05:
                    overall = "🔴 NEGATIVE"
                    impact  = "Unfavorable sentiment may create downward pressure"
                else:
                    overall = "🟡 NEUTRAL"
                    impact  = "Balanced sentiment unlikely to cause major price swings"

                print(f"\n   Overall Market Sentiment: {overall}")
                print(f"   Potential Impact: {impact}")

            print("="*75)

        except Exception as e:
            print("\n" + "="*75)
            print("📰 NEWS SENTIMENT ANALYSIS")
            print("="*75)
            print("⚠️  Unable to fetch news sentiment")
            print("="*75)

    # ── CAGR ──────────────────────────────────────────────────────────────
    def calculate_cagr(self, df):
        try:
            s      = df['Close'].iloc[0]
            e      = df['Close'].iloc[-1]
            n_yrs  = len(df) / 252
            if n_yrs > 0:
                return (((e / s) ** (1 / n_yrs)) - 1) * 100
            return 0
        except:
            return 0

    # ── full company analysis ─────────────────────────────────────────────
    def show_full_company_analysis(self, symbol, df, info, company_name, cfg):
        cur = self.currency
        try:
            fig   = go.Figure()
            ma_50  = df['Close'].rolling(50).mean()
            ma_200 = df['Close'].rolling(200).mean()

            fig.add_trace(go.Scatter(
                x=df.index, y=df['Close'],
                mode='lines', name='Historical Price',
                line=dict(color='#9D4EDD', width=2.5),
                fill='tozeroy', fillcolor='rgba(157, 78, 221, 0.12)'
            ))
            fig.add_trace(go.Scatter(
                x=df.index, y=ma_50,
                mode='lines', name='50-Day MA',
                line=dict(color='#FFA500', width=2, dash='dash')
            ))
            fig.add_trace(go.Scatter(
                x=df.index, y=ma_200,
                mode='lines', name='200-Day MA',
                line=dict(color='#00CED1', width=2, dash='dash')
            ))
            fig.update_layout(
                title=dict(
                    text='<b>Complete Price History with Moving Averages</b>',
                    font=dict(size=22, color='white'), x=0.5, xanchor='center'
                ),
                xaxis_title='<b>Date</b>',
                yaxis_title=f'<b>Price ({cur})</b>',
                template='plotly_dark',
                plot_bgcolor='#0d1117', paper_bgcolor='#0d1117',
                font=dict(color='white', size=13),
                hovermode='x unified', height=650, showlegend=True,
                legend=dict(bgcolor='rgba(0,0,0,0.7)',
                            bordercolor='gray', borderwidth=2)
            )
            fig.show()

            company_fullname = info.get('longName', info.get('shortName', 'N/A'))
            sector           = info.get('sector',   'N/A')
            industry         = info.get('industry', 'N/A')
            market_cap       = info.get('marketCap', 0)
            pe_ratio         = info.get('trailingPE', 'N/A')

            if market_cap > 0:
                if market_cap >= 1e12:
                    market_cap_str = f"{cur}{market_cap / 1e12:.2f} Trillion"
                elif market_cap >= 1e9:
                    market_cap_str = f"{cur}{market_cap / 1e9:.2f} Billion"
                else:
                    market_cap_str = f"{cur}{market_cap / 1e6:.2f} Million"
            else:
                market_cap_str = 'N/A'

            pe_ratio_str = f"{pe_ratio:.2f}" if isinstance(pe_ratio, (int, float)) else "N/A"
            cagr         = self.calculate_cagr(df)

            first_price  = df['Close'].iloc[0]
            last_price   = df['Close'].iloc[-1]
            total_return = ((last_price - first_price) / first_price) * 100

            cur_ma50  = ma_50.iloc[-1]  if not pd.isna(ma_50.iloc[-1])  else 0
            cur_ma200 = ma_200.iloc[-1] if not pd.isna(ma_200.iloc[-1]) else 0

            if last_price > cur_ma50 and last_price > cur_ma200:
                trend_strength, trend_emoji = "Strong Uptrend",         "📈 🟢"
            elif last_price < cur_ma50 and last_price < cur_ma200:
                trend_strength, trend_emoji = "Strong Downtrend",       "📉 🔴"
            else:
                trend_strength, trend_emoji = "Sideways/Consolidation", "↔️ 🟡"

            print("\n" + "="*75)
            print("🏢 COMPLETE COMPANY ANALYSIS")
            print("="*75)
            print(f"📌 Company Name: {company_fullname}")
            print(f"🏭 Sector: {sector}")
            print(f"🏗️  Industry: {industry}")
            print(f"💰 Market Capitalization: {market_cap_str}")
            print(f"📊 P/E Ratio: {pe_ratio_str}")
            print("="*75)

            print("\n" + "="*75)
            print("📈 LONG-TERM GROWTH INTELLIGENCE")
            print("="*75)
            print(f"📊 CAGR (Compound Annual Growth Rate): {cagr:+.2f}%")
            print(f"💹 Total Historical Return: {total_return:+.2f}%")
            print(f"🎯 Current Trend: {trend_strength} {trend_emoji}")
            print("="*75)

            growth_score   = 0
            verdict_reasons = []

            if cagr > 20:
                growth_score += 3
                verdict_reasons.append(f"✓ Exceptional CAGR of {cagr:.1f}% shows strong growth")
            elif cagr > 12:
                growth_score += 2
                verdict_reasons.append(f"✓ Strong CAGR of {cagr:.1f}% indicates solid growth")
            elif cagr > 5:
                growth_score += 1
                verdict_reasons.append(f"◐ Moderate CAGR of {cagr:.1f}%")
            else:
                verdict_reasons.append(f"✗ Low CAGR of {cagr:.1f}% shows weak growth")

            if market_cap > 1e12:
                growth_score += 2
                verdict_reasons.append("✓ Large-cap stability with substantial market presence")
            elif market_cap > 1e11:
                growth_score += 1
                verdict_reasons.append("◐ Mid-cap with growth potential")

            if trend_strength == "Strong Uptrend":
                growth_score += 2
                verdict_reasons.append("✓ Strong uptrend indicates positive momentum")
            elif trend_strength == "Strong Downtrend":
                growth_score -= 2
                verdict_reasons.append("✗ Downtrend shows negative momentum")

            if growth_score >= 5:
                verdict, verdict_summary = "LONG-TERM BUY 🟢", "Strong fundamentals and growth trajectory"
            elif growth_score >= 2:
                verdict, verdict_summary = "HOLD 🟡", "Decent fundamentals, monitor for entry points"
            else:
                verdict, verdict_summary = "AVOID 🔴", "Weak fundamentals, better opportunities elsewhere"

            print("\n" + "="*75)
            print("🎯 FINAL INVESTMENT VERDICT")
            print("="*75)
            print(f"💡 Decision: {verdict}")
            print(f"📝 Summary: {verdict_summary}")
            print(f"\n📋 Key Factors:")
            for reason in verdict_reasons[:5]:
                print(f"   • {reason}")
            print("="*75)

            self.get_news_sentiment_analysis(symbol, company_name, cfg)

        except Exception as e:
            print(f"Error in company analysis: {e}")

    # ── main entry point ──────────────────────────────────────────────────
    def run(self):
        print("\n" + "="*75)
        print("🚀 GLOBAL STOCK AI PLATFORM - PROFESSIONAL EDITION")
        print("    AI-Powered Investment Intelligence System")
        print("="*75)

        # ── Step 1 : market selection ──────────────────────────────────────
        cfg              = self.select_country()
        self.country_cfg = cfg
        self.currency    = cfg['currency']
        self.symbol_map  = cfg['symbol_map']

        # ── Step 2 : company / ticker input ───────────────────────────────
        country_flag = cfg['flag']
        country_name = cfg['name']
        cur          = self.currency

        print(f"\n{country_flag} [{country_name}] — Exchange: {cfg['exchange']}")
        print("─"*75)

        sample_keys = list(cfg['symbol_map'].keys())[:12]
        print(f"💡 Examples: {', '.join(k.upper() for k in sample_keys)}, ...")
        print("─"*75)

        company_input = input(
            f"\n📌 Enter Company Name / Ticker "
            f"(e.g., {sample_keys[0].upper()}): "
        ).strip()

        symbol = self.resolve_symbol(company_input, cfg)
        print(f"\n🔍 Resolved Symbol: {symbol}")
        print("⏳ Fetching live market data...")

        df, info, live_price = self.fetch_data(symbol)

        if df is None:
            print("\n❌ ERROR: Unable to fetch data.")
            print("   • Check the company name / ticker spelling")
            print("   • Some exchanges may have limited data availability")
            print(f"   • Try the exact ticker (e.g., {symbol})")
            return

        print(f"✅ Successfully loaded {len(df)} days of historical data")
        print(f"💵 Current Live Price: {cur}{live_price:.2f}")

        # ── Step 3 : mode selection ────────────────────────────────────────
        print("\n" + "="*75)
        print("📋 SELECT ANALYSIS MODE")
        print("="*75)
        print("1. 🔮 3-Day AI Forecast")
        print("2. 🔮 7-Day AI Forecast")
        print("3. 🔮 30-Day AI Forecast")
        print("4. 🏢 Complete Company Analysis")
        print("="*75)

        choice = input("\nEnter your choice (1-4): ").strip()

        if choice == '4':
            self.show_full_company_analysis(symbol, df, info, company_input, cfg)
            return

        days_map = {'1': 3, '2': 7, '3': 30}
        if choice not in days_map:
            print("\n❌ Invalid choice. Please select 1-4.")
            return

        days = days_map[choice]

        # ── Step 4 : train & predict ───────────────────────────────────────
        print(f"\n⏳ Training advanced hybrid AI model for {days}-day forecast...")
        print("   📊 Ensemble: RandomForest + GradientBoosting")
        print("   📈 Features: Technical indicators, momentum, volatility")

        rf_model, gb_model, df_feat, rmse, accuracy, feature_cols = \
            self.train_hybrid_model(df)

        if rf_model is None:
            print("\n❌ ERROR: Unable to train model. Insufficient data.")
            return

        print("✅ Model training complete")
        print(f"✅ Backtest accuracy: {accuracy:.2f}%")
        print(f"✅ Model RMSE: {cur}{rmse:.2f}")

        print(f"\n⏳ Generating {days}-day AI predictions...")
        predictions = self.predict_future_hybrid(
            rf_model, gb_model, df_feat, days, feature_cols)

        if predictions is None:
            print("\n❌ ERROR: Prediction generation failed")
            return

        print("✅ Predictions generated successfully")

        current_price   = live_price
        predicted_price = predictions[-1]

        technical_signals = self.get_technical_signals(df_feat)
        signal, pct_change, color, emoji, reasons = self.generate_smart_decision(
            current_price, predicted_price, technical_signals, accuracy
        )

        # ── Step 5 : display all outputs ──────────────────────────────────
        self.plot_professional_forecast(
            df, predictions, days, current_price, rmse, signal, pct_change, color)
        self.display_confidence_system(accuracy, rmse, current_price)
        self.display_risk_assessment(technical_signals, current_price, predictions, rmse)
        self.display_smart_decision(signal, reasons, emoji)
        self.display_expected_returns(current_price, predicted_price, rmse, pct_change)
        self.display_prediction_table(predictions, df, rmse)
        self.get_news_sentiment_analysis(symbol, company_input, cfg)

        print("\n" + "="*75)
        print("✅ ANALYSIS COMPLETE")
        print("="*75)
        print("\n⚠️  DISCLAIMER:")
        print("   This is an AI-based decision support tool for educational purposes.")
        print("   Past performance does not guarantee future results.")
        print("   Always conduct your own research and consult a financial advisor.")
        print("   Invest at your own risk.")
        print("="*75)


if __name__ == "__main__":
    platform = GlobalStockAIPlatform()
    platform.run()