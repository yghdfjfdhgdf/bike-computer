# Bike Computer

A bike computer for a stationary bike that has no smart features. Point a webcam at the pedals, and it counts the turns from the video.

![The demo running](screenshot.png)

It shows speed, distance, cadence, average and top speed, riding time and a speed graph, and saves your rides. Everything runs on your PC, and no video leaves it.

## Trying it out

You need Python 3.10 or newer.

```
pip install -r requirements.txt
python bike_computer.py --demo
```

The demo is a fake spinning pedal, so you don't need a bike or a camera. Choose **Sticker** to see it count.

For a real ride, run `python bike_computer.py` and pick your camera at the top.

## Three ways to count

| Mode | How it works | Good for |
|---|---|---|
| **Feet** | Finds your leg by itself and follows one ankle | A camera that sees you from hip to foot |
| **Sticker** | Follows bright tape on the pedal or your shoe. Click it in the video first | A close-up of the pedals |
| **Zone** | Counts each time something passes through a box you drag | When the other two struggle |

It has only been used on Windows, with one bike.

Feet mode needs Google's pose model, about 6 MB. In PowerShell, in this folder:

```powershell
curl.exe -L --create-dirs -o models/pose_landmarker_lite.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

## Getting the speed right

A stationary bike has no real distance, so the speed comes from **metres per pedal turn**. It starts at 6, about a middle gear on a road bike. If your bike has its own display, ride for a minute, divide its distance by the pedal turns shown here, and set that.

## Keys

Everything can be clicked. There are keys too:

| Key | Does |
|---|---|
| Space | Count one turn by hand |
| P | Pause or carry on |
| M | Next mode |
| C | Clear the zone |
| R, twice | Reset |
| S | Save the ride |
| [ and ] | Metres per pedal turn |
| - and = | Colour match |
| F11 | Full screen |
| Esc or Q | Quit, which saves the ride |

The ride is also saved every minute. `python bike_computer.py --selftest` checks the counting.

## Licence

[MIT](LICENSE). The pose model is Google's, and has its own licence.
