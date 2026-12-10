#!/bin/bash
# Stops the desktop for this session only. Does NOT change the boot target (it keeps booting into the desktop).
# Run from SSH or a text console (Ctrl+Alt+F3). Undo: bash ~/gui_on.sh  (or reboot)
if [ -n "$DISPLAY" ]; then echo "Run this from Ctrl+Alt+F3 or SSH, not from a terminal inside the desktop."; exit 1; fi
sudo systemctl isolate multi-user.target && sleep 3 && echo "desktop off | boot target is still: $(systemctl get-default) | RAM used $(free -m | awk 'NR==2{print $3}') MB"
