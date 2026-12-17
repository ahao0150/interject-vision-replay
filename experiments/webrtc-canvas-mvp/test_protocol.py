import unittest
from agent import Click, Key
from server import validate_action

class ProtocolTest(unittest.TestCase):
    def test_click_and_key_only(self):
        self.assertEqual(validate_action(Click(1,80,80)),{"type":"click","rev":1,"x":80,"y":80})
        self.assertEqual(validate_action(Key(1)),{"type":"key","rev":1,"key":"Enter"})

    def test_unsupported_action_or_target(self):
        for action in (None, {"type":"unknown"}, Click(True,80,80), Click(16,80,80),
                       Click(1,-1,80), Click(1,81,80), Key(1,"F12")):
            self.assertIsNone(validate_action(action),action)

if __name__=="__main__":
    unittest.main()
