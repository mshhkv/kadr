"""SVG paths with the smooth curves S / T and arcs parse as a browser draws them (they crashed the parser before)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from kadr.render import svg_path


def bounds(d):
    b = svg_path(d).computeTightBounds()
    return round(b.left(), 1), round(b.top(), 1), round(b.right(), 1), round(b.bottom(), 1)


def test():
    # S reflects the last control point: the same curve written out with C
    assert bounds('M 0 0 C 10 20 30 20 40 0 S 70 -20 80 0') == bounds('M 0 0 C 10 20 30 20 40 0 C 50 -20 70 -20 80 0')
    assert bounds('M 0 0 c 10 20 30 20 40 0 s 30 -20 40 0') == bounds('M 0 0 C 10 20 30 20 40 0 C 50 -20 70 -20 80 0')
    # T reflects the last quadratic control point
    assert bounds('M 0 0 Q 20 40 40 0 T 80 0') == bounds('M 0 0 Q 20 40 40 0 Q 60 -40 80 0')
    # a pin: two lines and an arc closed
    assert bounds('M 0 0 L -34 -60 A 40 40 0 1 1 34 -60 Z')[3] == 0.0
    # numbers left over do not crash
    svg_path('M 0 0 C 10 20 30')
    print('svg smooth: ok')


if __name__ == '__main__':
    test()
