`hardware_camera.png` is an unlabelled 800x600 camera frame recorded during the
first hardware setup, copied unchanged from
`dinov3_hardware_handoff/live_images/camera_1794817149_506456748.png`.

It checks transport, model execution and visualization plumbing. It is not a
ground-truth mask or part of an accuracy evaluation for either experiment.

`curved_gate4_masks.npz` contains four 800x600 model-output masks (class IDs
0/1/2 only) and source timestamps from the November 30 read-only camera audit
under `log/autorace_tuning/gap_masks/`. These are saved predictions, not hand
labels. The regression test removes a 20-pixel strip around the control row to
check short-gap recovery, bounds the change from the unbroken estimate, and
checks that a long missing strip still rejects the lane. It does not establish
physical lane accuracy or moving-robot performance.
