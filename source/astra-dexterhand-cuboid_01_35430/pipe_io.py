import select


class Pipe:
    def __init__(self, reader, writer, timeout=None):
        self.reader = reader
        self.writer = writer
        self.timeout = timeout

    def recv(self, count):
        if self.timeout is not None and not select.select([self.reader], [], [], self.timeout)[0]:
            raise TimeoutError("Controller timeout")
        return self.reader.read(count)

    def sendall(self, data):
        self.writer.write(data)
        self.writer.flush()
