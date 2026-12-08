import sys, glob, os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
for d in sys.argv[1:]:
    f = sorted(glob.glob(f"logs/{d}/events*"))[-1]
    ea = EventAccumulator(f, size_guidance={"scalars": 0}); ea.Reload()
    tags = ea.Tags()["scalars"]
    t = "time/fps" if "time/fps" in tags else tags[0]
    ev = ea.Scalars(t)
    print(d, t, ev[-1].step, round(ev[-1].value), "| wall", round(ev[-1].wall_time - ev[0].wall_time), "s")
