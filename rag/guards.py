import re

LIVE_DATA_PATTERNS = [
    r"\bwhere is my (order|package|parcel|shipment|delivery)\b",
    r"\btrack my (order|package|shipment)\b",
    r"\bmy (order|shipment|package) status\b",
    r"\bwhen will my (order|package) (arrive|be delivered)\b",
    r"\bmy account\b",
    r"\baccount balance\b",
    r"فين (الأوردر|الطلب|اوردري|طلبي|الشحنة|my order)",
    r"حالة (الأوردر|الطلب|الشحنة) بتاع",
    r"(الأوردر|الطلب|الشحنة) بتاع\w* هيوصل",
    r"امتى هيوصل (الطلب|الأوردر) بتاعي",
    r"حسابي",
    r"رصيدي",
]

PRICE_PATTERNS = [
    r"\bprice of\b",
    r"\bhow much (is|does)\b",
    r"\bwhat does .+ cost\b",
    r"\bcheapest\b",
    r"\bin stock\b",
    r"\bavailable now\b",
    r"سعر",
    r"بكام",
    r"عامل كام",
    r"أرخص",
    r"متوفر دلوقتي",
    r"كود خصم",
]


def classify_scope(question):
    text = question.lower()
    for pattern in LIVE_DATA_PATTERNS:
        if re.search(pattern, text):
            return "live_data"
    for pattern in PRICE_PATTERNS:
        if re.search(pattern, text):
            return "live_data"
    return "in_scope"


GUARD_MESSAGES = {
    "ar": "لا أستطيع الوصول إلى بيانات الطلبات أو الحسابات أو الأسعار الحالية. هذا نموذج أكاديمي يعتمد فقط على محتوى مركز المساعدة العام. لتتبع طلبك، اذهب إلى الحساب ثم الطلبات في موقع جوميا مصر.",
    "en": "I cannot access live order, account, or current price data. This academic prototype uses only public Help Center content. To track an order, go to Account, then Orders, on the Jumia Egypt website.",
}
