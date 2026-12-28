import unittest
from v1_40_4 import *
def tool(ref=PH,t=5):
    return dict(type="tool_call",name="image_to_video",arguments=dict(image_ref=ref,duration_seconds=t))
class Test(unittest.TestCase):
    def test_bind(self):
        y=tool()
        self.assertEqual(bind(y,"a"),tool("a"))
        self.assertEqual(y,tool())
    def test_no_guess(self):
        for a in ("b",None,"",42):
            self.assertEqual(score(v.dump(tool(a)),tool(),"a"),-1)
    def test_equal(self):
        for a in ("a",PH):self.assertEqual(score(v.dump(tool(a)),tool(),"a"),1)
    def test_abstain(self):
        self.assertIsNone(score(v.dump(tool("a")),tool(),None))
    def test_other_field(self):
        self.assertLess(score(v.dump(tool("a",3)),tool(),"a"),1)
    def test_source(self):
        msg=dict(role="tool",name="generate_image",content=v.dump(dict(ok=True,data=dict(artifact_id="a"))))
        self.assertEqual(resolve([msg],"image_to_video"),"a")
        self.assertIsNone(resolve([msg],"analyze_image"))
        self.assertIsNone(resolve([msg,dict(msg,content="{}")],"image_to_video"))
    def test_missing(self):
        a=tool();del a["arguments"]["image_ref"]
        self.assertEqual(score(v.dump(a),tool(),"a"),-1)
    def test_stats(self):
        a=stats([dict(old=[-1]*4,original_target=[1,-1,1,-1],verified=[None]*4,has_ref=True)])
        self.assertEqual(a["verified"]["scored"],0)
        self.assertEqual(a["original_target"]["varied"],1)
if __name__=="__main__":unittest.main()
