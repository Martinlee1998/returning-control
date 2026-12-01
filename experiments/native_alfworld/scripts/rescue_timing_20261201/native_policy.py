"""Same-history rescue timing interventions on the inherited native environment."""
from scripts.timing_development_20261201.collect import DevelopmentEpisode
from scripts.timing_return_20261201.collect import BURST, WINDOW


DELAYS = {"D0": 0, "D1": 1, "D2": 2}
ARMS = tuple(DELAYS)


class RescueEpisode(DevelopmentEpisode):
    def __init__(self, task, parent, arm, launch, slot):
        self.rescue_arm = arm
        self.original_eligible = parent["eligibility"] == "actionable_handback"
        self.checkpoint = self.rescue_start = None
        super().__init__(task, parent, 2, "permanent", launch, slot)

    def query_role(self):
        step = len(self.trace)
        if self.release_step is not None:
            start = self.release_step + 1 + DELAYS[self.rescue_arm]
            if start <= step < min(start + BURST, self.entry + WINDOW):
                return "expert"
        return "base"

    def request(self):
        request = super().request()
        request["tag"] = f'{self.task["id"]}_rescue_{self.rescue_arm}_{len(self.trace)}'
        return request

    def act(self, role, ident, result):
        step = len(self.trace)
        if self.release_step is not None and step == self.release_step + 1:
            self.checkpoint = step
        if role == "expert" and self.rescue_start is None:
            assert self.checkpoint is not None and step == self.checkpoint + DELAYS[self.rescue_arm]
            self.rescue_start = step
        return super().act(role, ident, result)

    def pack(self):
        return dict(super().pack(), arm=self.rescue_arm, rescue_checkpoint=self.checkpoint,
                    rescue_start=self.rescue_start, rescue_allowance=BURST,
                    original_eligible=self.original_eligible)
