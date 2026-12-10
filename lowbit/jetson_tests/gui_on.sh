#!/bin/bash
# Brings the desktop back for this session.
sudo systemctl isolate graphical.target && echo "desktop starting"
