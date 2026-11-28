#!/bin/sh
set -eu
export DISPLAY=:73 HOME=/root
tap() {
    for key do
        xdotool keydown "$key"
        sleep .12
        xdotool keyup "$key"
        sleep .53
    done
}
# The original screenshot has already verified the initial Stage row.
tap Down Right Right Right Down Right Down
tap Left Left Left Left Left Left Down Left Left Left Left Left
scrot -o /capture/configured-branch.png
xdotool keyup Left Right Up Down Shift_L z x
