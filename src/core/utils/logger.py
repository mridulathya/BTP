import os
import json
import sys
from . import constants as Constants
from datetime import datetime

class DummyLogger(object):
    def __init__(self, config, dirname=None, pretrained=None):
        self.config = config

        if dirname is None:
            if pretrained is None:
                raise Exception('Either --dir or --pretrained needs to be specified.')
            self.dirname = pretrained
        else:
            # If directory exists, append timestamp
            if os.path.exists(dirname):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                dirname = dirname + "_" + timestamp

            self.dirname = dirname
            os.makedirs(os.path.join(self.dirname, 'metrics'))

            self.log_json(
                config,
                os.path.join(self.dirname, Constants._CONFIG_FILE)
            )

        if config.get('logging', False):
            self.f_metric = open(
                os.path.join(self.dirname, 'metrics', 'metrics.log'),
                'a'
            )

        print("[Logger] Logging to:", self.dirname)

    def log_json(self, data, filename, mode='w'):
        with open(filename, mode) as outfile:
            json.dump(data, outfile, indent=4, ensure_ascii=False)

    def log(self, data, filename=None):
        print(data)

    def write_to_file(self, text):
        if self.config.get('logging', False):
            self.f_metric.write(text + '\n')
            self.f_metric.flush()

    def close(self):
        if self.config.get('logging', False):
            self.f_metric.close()

class Logger(object):
    def __init__(self, log_file):
        self.terminal = sys.stdout
        self.log = open(log_file, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        pass
