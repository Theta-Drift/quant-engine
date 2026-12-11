from quant_engine.bert import Finbert
from quant_engine.grpc import quant_pb2, quant_pb2_grpc


class FinbertServicer(quant_pb2_grpc.QuantEngineServicer):
    def __init__(self, finbert: Finbert) -> None:
        self.finbert = finbert

    def Finbert(self, request, context):
        scores = self.finbert.predict(request.text)
        return quant_pb2.FinbertResponse(scores=scores)
