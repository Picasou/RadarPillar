"""Thin shim: 唯一实现在 tracker.python.modules.rosbag_loader (此包不放逻辑, 供 tools/scripts 旧路径保持可用)."""
from importlib import import_module as _import_module

_impl = _import_module('tracker.python.modules.rosbag_loader')
for _name in (n for n in vars(_impl) if not n.startswith('__')):
    globals()[_name] = getattr(_impl, _name)
