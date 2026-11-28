import logging

from fastapi import APIRouter, HTTPException, Request

from app.schemas.request import OptimizeRequest
from app.schemas.response import HealthResponse, OptimizeResponse
from app.services.prompt_optimizer import InvalidPromptError, PromptOptimizer

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    st = request.app.state
    compressor, evaluator = st.compressor, st.evaluator
    model_loaded = bool(compressor and compressor.is_loaded)
    sem_loaded = bool(evaluator and evaluator.is_loaded)
    return HealthResponse(
        status="ok" if model_loaded and sem_loaded else "degraded",
        model_loaded=model_loaded, semantic_model_loaded=sem_loaded,
        device=compressor.device if model_loaded else "none",
        semantic_device=evaluator.device if sem_loaded else "none",
        model_dir=str(st.settings.model_dir), token_encoding=st.settings.token_encoding,
        semantic_threshold=st.settings.semantic_threshold, errors=list(st.load_errors))


@router.post("/optimize", response_model=OptimizeResponse)
def optimize(body: OptimizeRequest, request: Request) -> OptimizeResponse:
    # A plain def runs in FastAPI's thread pool, so model inference does not block the event loop.
    st = request.app.state
    if not (st.compressor and st.compressor.is_loaded and st.evaluator and st.evaluator.is_loaded):
        raise HTTPException(503, "Models are not loaded. Check GET /api/health for details.")
    if len(body.prompt) > st.settings.max_input_chars:
        raise HTTPException(413, f"Prompt is longer than {st.settings.max_input_chars} characters.")
    try:
        outcome = PromptOptimizer(st.compressor, st.evaluator, st.settings).optimize(body.prompt)
    except InvalidPromptError as exc:
        raise HTTPException(422, str(exc)) from exc
    return OptimizeResponse.from_outcome(outcome)
