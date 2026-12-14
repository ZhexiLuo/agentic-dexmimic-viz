"""Framed H2R messages over subprocess pipes."""

from select import select


class Pipes:
    def __init__(self, reader, writer, timeout=90):
        self.reader = reader
        self.writer = writer
        self.timeout = timeout

    def recv(self, count):
        if not select([self.reader], [], [], self.timeout)[0]:
            raise TimeoutError()
        return self.reader.read1(count)

    def sendall(self, data):
        self.writer.write(data)
        self.writer.flush()
