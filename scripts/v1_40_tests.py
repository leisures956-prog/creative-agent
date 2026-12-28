import unittest
from v1_40 import reward,dump,parse,diff
class Test(unittest.TestCase):
    def setUp(self):
        self.y=dict(type="tool_call",name="image_to_video",arguments=dict(image_ref="<runtime_image_ref>",duration_seconds=5))
    def score(self,**kwargs):
        return reward(dump(dict(self.y,arguments=dict(self.y["arguments"],**kwargs))),self.y)
    def test_exact(self):self.assertEqual(self.score(),1)
    def test_bad(self):
        for x in ["", "[]", '{"a":1,"a":2}', '{"a":NaN}',dump(self.y)+" junk"]:
            self.assertEqual(reward(x,self.y),-1)
    def test_ref(self):self.assertEqual(self.score(image_ref="guess.png"),-1)
    def test_time(self):
        for v in [True,11,0,"5"]:self.assertEqual(self.score(duration_seconds=v),-1)
        self.assertEqual(self.score(duration_seconds=4),0.25)
    def test_extra(self):self.assertEqual(self.score(foo=1),-1)
    def test_name(self):self.assertEqual(reward(dump(dict(self.y,name="foo")),self.y),-1)
    def test_response(self):self.assertEqual(reward('{"type":"response","content":"b"}',dict(type="response",content="a")),0)
    def test_diff(self):self.assertEqual(diff(dict(self.y,arguments={"duration_seconds":5}),self.y),["missing:image_ref"])
if __name__=="__main__":unittest.main()
