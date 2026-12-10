"""mjlab の play を，速さ指示のスライダーなしで起動する．
キックや起き上がりの環境では速さの範囲が 0 のため，
viser のスライダー作成で AssertionError になるのを避ける．"""
import sys
from mjlab.tasks.velocity.mdp import velocity_command as vc

for _name in dir(vc):
    _obj = getattr(vc, _name)
    if isinstance(_obj, type) and "create_gui" in vars(_obj):
        _obj.create_gui = lambda self, *args, **kwargs: None

from mjlab.scripts.play import main

sys.exit(main())
