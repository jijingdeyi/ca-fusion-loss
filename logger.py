import os
import time
import logging


def setup_logger(logpth, run_id=None):
    os.makedirs(logpth, exist_ok=True)
    
    if run_id is None:
        run_id = time.strftime('%Y%m%d-%H%M%S')
    logfile = f'{run_id}.log'
    logfile = os.path.join(logpth, logfile)
        
    FORMAT = '%(levelname)s %(filename)s(%(lineno)d): %(message)s'
    logging.basicConfig(level=logging.INFO, format=FORMAT, filename=logfile)
    logging.root.addHandler(logging.StreamHandler())