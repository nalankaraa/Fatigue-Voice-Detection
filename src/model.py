from transformers import Wav2Vec2ForSequenceClassification

from configs.config import ID2LABEL, LABEL2ID, MODEL_NAME


def create_model(model_name: str = MODEL_NAME) -> Wav2Vec2ForSequenceClassification:
    return Wav2Vec2ForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
