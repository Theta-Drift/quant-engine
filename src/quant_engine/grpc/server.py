import logging
from concurrent import futures

import grpc

from quant_engine.bert import Finbert
from quant_engine.grpc import quant_pb2_grpc
from quant_engine.grpc.servicers.finbert import FinbertServicer

DEFAULT_PORT = 50051

logger = logging.getLogger(__name__)


def create_server() -> grpc.server:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    finbert = Finbert()
    quant_pb2_grpc.add_QuantEngineServicer_to_server(FinbertServicer(finbert), server)
    return server


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    server = create_server()
    server.add_insecure_port(f"[::]:{DEFAULT_PORT}")
    server.start()
    logger.info("quant-engine gRPC server listening on port %d", DEFAULT_PORT)
    server.wait_for_termination()


if __name__ == "__main__":
    main()
