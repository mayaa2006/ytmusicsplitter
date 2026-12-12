ytsplit for Windows
===================

1. Unzip this folder anywhere (e.g. C:\ytsplit). Keep all the files together.
2. Double-click ytsplit.exe.
3. Search YouTube or paste links, tick what you want split, press Start.

Rebuilding a Mixcraft project's split files: open the "Project / list" tab and
open your .mx9 (or a .txt with one file name per line). The app finds the YouTube
upload with the same length as the file your project used, splits it, and saves
it under the exact file name into the project's folder. Songs marked ? need you
to pick the video (double-click them).

The first run downloads the AI models (about 0.6-1.5 GB depending on what you tick),
so it takes a few minutes. After that it's fast.

Needs: Windows 10/11, 64-bit. An NVIDIA graphics card with an up-to-date driver
makes it much faster; without one it still works, just slowly.

Your split tracks go to Music\ytsplit by default (change it in the app).
Logs: %LOCALAPPDATA%\ytsplit\ytsplit.log
