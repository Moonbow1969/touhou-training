import unittest
from hp_labels import adjacent_qualified
from phase_signature import phase_signature

class NativeClockTests(unittest.TestCase):
    before = dict(tick="40",boss_pointer="1234",max_hp="15000",active="1",
                  spell_timer="70",capture_eligible="1",lifetime_callback="-1",
                  timer_callback_tick="3000",timer_callback_sub="39",boss_elapsed="70",
                  spell_index="3",supervisor="2",boss_present="1")

    def after(self,**overrides):
        return dict(self.before,**{"tick":"41","boss_elapsed":"71","spell_timer":"71",**overrides})

    def test_capture_bonus_advance(self):
        self.assertIsNone(adjacent_qualified(self.before,self.after()))

    def test_flat_bonus_with_confirmed_loss_of_bonus(self):
        a=dict(self.before,capture_eligible="0")
        b=self.after(capture_eligible="0",spell_timer="70")
        self.assertIsNone(adjacent_qualified(a,b))
        self.assertIsNotNone(adjacent_qualified(a,b,require_bonus_clock=True))

    def test_lost_bonus_boundary(self):
        self.assertIsNotNone(adjacent_qualified(self.before,self.after(capture_eligible="0",spell_timer="70")))

    def test_inactive_bonus_does_not_overrule_enemy_clock_or_owner(self):
        for change in ({"boss_elapsed":"70"},{"boss_elapsed":"72"},{"tick":"42"},{"active":"0"},{"boss_pointer":"4321"},{"timer_callback_sub":"48"},{"max_hp":"2000"},{"spell_timer":"2"}):
            with self.subTest(change=change):
                self.assertIsNotNone(adjacent_qualified(self.before,self.after(**change)))

    def test_deadline(self):
        a=dict(self.before,boss_elapsed="2999")
        self.assertIsNotNone(adjacent_qualified(a,self.after(boss_elapsed="3000")))

    def test_phase_identity(self):
        self.assertEqual(phase_signature(self.before),"normal_spell1_id3")
        self.assertEqual(phase_signature(dict(self.before,active="0")),"unknown")
        self.assertEqual(phase_signature(dict(self.before,active="0",boss_sub="38",lifetime_callback="1700",timer_callback_tick="2400",timer_callback_sub="42")),"nonspell1_sub38")
        self.assertEqual(phase_signature(dict(self.before,active="1",spell_index="7")),"normal_final_spell_id7")

if __name__=="__main__":unittest.main()

