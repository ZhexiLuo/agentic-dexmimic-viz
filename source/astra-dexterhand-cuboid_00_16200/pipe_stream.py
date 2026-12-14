"""Length-framed benchmark messages over local subprocess pipes."""


class PipeStream:
    def __init__(self, reader, writer):
        self.recv = reader.read
        self.writer = writer

    def sendall(self, data):
        self.writer.write(data)
        self.writer.flush()
