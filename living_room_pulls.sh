#!/bin/bash

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

. ./venv/bin/activate

python3 generate_pulls.py example_images.png \
    --out-dir pulls_stl \
    --depth 10.0 \
    --draft-angle 10.0 \
    --mm-per-pixel 0.13 \
    --smooth 2.0 \
    --min-area 200 \
    --add-nut \
    --scale-factor 2 \
    --edge-radius 2
