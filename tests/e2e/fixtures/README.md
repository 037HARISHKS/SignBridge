# E2E fixtures

`hand_victory.jpg` is MediaPipe's public test image `victory.jpg`
(https://storage.googleapis.com/mediapipe-assets/victory.jpg, Apache-2.0, from the
MediaPipe project). `run.sh` converts it to a looping Y4M clip that Chrome plays as
a fake webcam, so the tests check MediaPipe on a real hand photo.
The generated `.y4m` file is not committed.
