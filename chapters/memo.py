"""Results of slow calculations, kept between runs: decorate a function with @kept(state). state() returns whatever the result depends on beside the arguments.
The key contains the source of the file in which the function is, so that a changed program calculates again. What cannot be pickled is calculated each time. To forget everything: rm -r chapters/.memo"""
import functools, hashlib, os, pickle, sys
FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.memo')


def kept(state=lambda: None):
    def wrap(f):
        with open(sys.modules[f.__module__].__file__, 'rb') as source:
            own = source.read()
        @functools.wraps(f)
        def g(*a, **k):
            try: key = hashlib.sha256(own + f.__qualname__.encode() + pickle.dumps((a, sorted(k.items()), state()))).hexdigest()[:32]
            except Exception: return f(*a, **k)
            path = os.path.join(FOLDER, key)
            try:
                with open(path, 'rb') as saved:
                    return pickle.load(saved)
            except Exception: pass
            r = f(*a, **k)
            try:
                os.makedirs(FOLDER, exist_ok=True)
                tmp = f'{path}.{os.getpid()}'
                with open(tmp, 'wb') as saved:
                    pickle.dump(r, saved)
                os.replace(tmp, path)
            except Exception: pass
            return r
        return g
    return wrap
