"""只验证检索与改写，不调用云端、不写真实知识库。"""

import copy
import unittest

from edumind.retrieval import rank, rewrite


def passage(key, text):
    return {"id": key, "title": "", "text": text, "version": 1, "location": "第 1 段"}


ITEMS = [
    passage("a", "数学年卡 AZ-A12，售价 100 元，包含录播课和每月答疑。"),
    passage("b", "数学半年卡 AZ-A06，售价 60 元，包含录播课，不含每月答疑。"),
    passage("c", "科学半年卡 AZ-C06，价格 50 元，包含实验演示。"),
    passage("d", "手机和学习机可以切换，请使用同一账号登录。"),
    passage("e", "同一账号不能同时在两个设备播放。"),
    passage("f", "数学分数课，四分之一就是将整体分成同样大的四份并取一份。"),
]


class RetrievalTests(unittest.TestCase):
    def test_code_is_an_atomic_filter(self):
        # 即使另一个片段的描述更接近问题，编号也不能混淆。
        for method in ("bm25", "vector", "hybrid"):
            hits = rank("az-a06 包含录播课和月度答疑吗？", ITEMS, method)
            self.assertEqual([h["id"] for h in hits], ["b"])
            self.assertFalse(rank("AZ-C66 多少钱？", ITEMS, method))

    def test_compare_and_device_rules(self):
        hits = rank("数学年卡和半年卡有什么区别？", ITEMS, top_k=2)
        self.assertEqual({h["id"] for h in hits}, {"a", "b"})
        hits = rank("学习机和手机可以同时看课吗？", ITEMS)
        self.assertEqual({h["id"] for h in hits}, {"d", "e"})

    def test_no_evidence(self):
        for q in ("", "   ", "四分之三", "我买的课开通了吗？", "数学半年卡支持退款吗？", "海王星的质量"):
            self.assertEqual(rank(q, ITEMS), [], q)
        self.assertEqual(rank("退款", [passage("policy", "退款在三个工作日内处理")])[0]["id"], "policy")

    def test_previous_context(self):
        q = "数学年卡多少钱？"
        for followup in ("那半年卡呢？", "那半年呢？"):
            rewritten = rewrite(followup, q)
            self.assertEqual(rank(rewritten, ITEMS)[0]["id"], "b")
        self.assertEqual(rank(rewrite("那科学半年卡呢？", q), ITEMS)[0]["id"], "c")
        self.assertEqual(rewrite("哪节课讲到了四分之一？", q), "哪节课讲到了四分之一？")

    def test_attribute_needs_evidence(self):
        # 有时间安排或数值时必须允许命中，防止直接屏蔽整类问法。
        items = [passage("video", "课堂演示了电灯和开关。")]
        q = "电灯的功率多少瓦？"
        self.assertFalse(rank(q, items))
        items.append(passage("watts", "电灯额定功率为 12 瓦。"))
        self.assertEqual(rank(q, items)[0]["id"], "watts")
        schedule = "数学年卡的老师答疑在星期几？"
        self.assertFalse(rank(schedule, ITEMS))
        items = ITEMS + [passage("week", "数学年卡每周三答疑。")]
        self.assertEqual(rank(schedule, items)[0]["id"], "week")

    def test_cloud_vector_can_supply_a_match_without_literal_overlap(self):
        remote = {"g": 0.89, "a": 0.12}
        docs = ITEMS + [passage("g", "冰块遇热变成水")]
        self.assertEqual(rank("固体熔化", docs, "vector", semantic=remote)[0]["id"], "g")
        self.assertEqual(rank("固体熔化", docs, "hybrid", semantic=remote)[0]["id"], "g")
        self.assertFalse(rank("固体熔化", docs, "bm25", semantic=remote))

    def test_result_does_not_mutate_input(self):
        saved = copy.deepcopy(ITEMS)
        self.assertEqual(rank("课程", []), [])
        self.assertEqual(rank("数学", ITEMS, top_k=0), [])
        self.assertEqual(rank("哪一节讲了四分之一？", ITEMS)[0]["id"], "f")
        self.assertEqual(ITEMS, saved)
        with self.assertRaises(ValueError):
            rank("数学", ITEMS, "unknown")

