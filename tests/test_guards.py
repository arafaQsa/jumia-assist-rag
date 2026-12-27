import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.guards import classify_scope


def test_live_data_questions_are_guarded():
    assert classify_scope("Where is my order now?") == "live_data"
    assert classify_scope("فين الأوردر بتاعي دلوقتي؟") == "live_data"
    assert classify_scope("What is the price of the latest iPhone?") == "live_data"
    assert classify_scope("إيه كود خصم شغال دلوقتي؟") == "live_data"


def test_policy_questions_stay_in_scope():
    assert classify_scope("How many days do I have to return a product?") == "in_scope"
    assert classify_scope("إمتى الدفع عند الاستلام مش بيكون متاح؟") == "in_scope"
    assert classify_scope("الشحن بياخد كام يوم للقاهرة؟") == "in_scope"


def test_guard_paraphrases_and_false_positives():
    assert classify_scope("Where is my package right now?") == "live_data"
    assert classify_scope("امتى هيوصل الطلب بتاعي؟") == "live_data"
    assert classify_scope("عايز أعرف حالة الشحنة بتاعتي") == "live_data"
    assert classify_scope("What does the iPhone cost these days?") == "live_data"
    assert classify_scope("الموبايل ده عامل كام النهاردة؟") == "live_data"
    assert classify_scope("فين my order يا جماعة؟") == "live_data"
    assert classify_scope("How do I return an order if it arrives damaged?") == "in_scope"
    assert classify_scope("إزاي أرجع طلب وصلني تالف؟") == "in_scope"
    assert classify_scope("What is the return period for orders?") == "in_scope"
    assert classify_scope("مدة إرجاع الطلبات قد إيه؟") == "in_scope"
