from app.services.gateway import RoundRobinWorkerPool, WorkerEndpoint


def test_round_robin_worker_pool_cycles_workers():
    pool = RoundRobinWorkerPool(
        [
            WorkerEndpoint(name="npu0_w0", url="http://127.0.0.1:8868"),
            WorkerEndpoint(name="npu0_w1", url="http://127.0.0.1:8869"),
        ]
    )

    assert [pool.next_worker().name for _ in range(5)] == [
        "npu0_w0",
        "npu0_w1",
        "npu0_w0",
        "npu0_w1",
        "npu0_w0",
    ]
