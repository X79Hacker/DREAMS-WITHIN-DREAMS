import cv2
from pathlib import Path

folders = {
    "Pi": Path(r"C:\DWD_Physical\pi_20261223_103055"),
    "Phone": Path(r"C:\DWD_Physical\phone_trial04")
}

for name, folder in folders.items():
    files = sorted(folder.glob("*.jpg"))
    i = 0

    while True:
        img = cv2.imread(str(files[i]))
        img = cv2.resize(img, (960, 540))

        cv2.putText(
            img, f"{name} | Frame {files[i].stem}",
            (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
            0.9, (0, 255, 0), 2
        )

        cv2.imshow(name, img)
        key = cv2.waitKey(0) & 255

        if key == ord("d"):
            i = min(i + 1, len(files) - 1)
        elif key == ord("a"):
            i = max(i - 1, 0)
        elif key == ord("w"):
            i = min(i + 15, len(files) - 1)
        elif key == ord("s"):
            i = max(i - 15, 0)
        elif key == ord("q"):
            break

    cv2.destroyAllWindows()