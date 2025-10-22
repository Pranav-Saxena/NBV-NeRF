import os
from pyhocon import ConfigFactory

default_conf="conf/default_mv.conf"
EXPCONF_PATH = os.path.join('', "expconf.conf")
expconf = ConfigFactory.parse_file(EXPCONF_PATH)
a_conf = expconf.get_string("config." + 'srn', default_conf)
conf = ConfigFactory.parse_file(a_conf)
print(conf)