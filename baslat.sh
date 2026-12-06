#!/bin/bash
source ~/.bashrc
pkill -9 -f "gz" 2>/dev/null || true
pkill -9 -f "arducopter" 2>/dev/null || true
sleep 2
trap "pkill -9 -f 'gz' 2>/dev/null; pkill -9 -f 'arducopter' 2>/dev/null; exit" SIGINT SIGTERM EXIT
echo "[1/2] Gazebo arka planda baslatiliyor..."
gz sim -v1 -r -s iris_runway.sdf > /tmp/gazebo.log 2>&1 &
sleep 8
echo "[2/2] ArduPilot konsolu aciliyor..."
cd ~/ardupilot
./Tools/autotest/sim_vehicle.py -v ArduCopter -f gazebo-iris --model JSON
