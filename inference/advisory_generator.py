# ─────────────────────────────────────────────────────────────
# inference/advisory_generator.py
#
# Generates multilingual treatment advisory text for the
# diagnosed disease using two approaches:
#
# Approach 1 (Template-based, default for edge):
#   Pre-written advisory templates in each language.
#   Zero inference time, works fully offline.
#   Use this for deployment on edge devices.
#
# Approach 2 (mT5-based generation, optional):
#   Uses a fine-tuned mT5-small model for dynamic generation.
#   More flexible, handles novel disease descriptions.
#   Requires ~300MB model download.
#   Enable with: use_model=True in __init__
#
# WHY two approaches?
# Edge devices (Raspberry Pi, mobile) may not have enough RAM
# for a seq2seq model on top of HCF. Templates provide
# instant, reliable advisories for the most common diseases.
# ─────────────────────────────────────────────────────────────

from typing import Dict, Optional


# ── Template-based advisory database ─────────────────────────
# Structure: disease_key → {language_code: advisory_text}
# disease_key = simplified disease name (lowercase, no special chars)

ADVISORY_TEMPLATES: Dict[str, Dict[str, str]] = {
    "tomato_late_blight": {
        "en": (
            "Late Blight (Phytophthora infestans) detected.\n"
            "Treatment: Apply copper-based fungicide (Copper Oxychloride 50% WP) "
            "at 3g/L every 7-10 days. Remove and destroy infected plant parts. "
            "Avoid overhead irrigation. Improve air circulation by pruning. "
            "Apply Mancozeb 75% WP as preventive spray."
        ),
        "hi": (
            "टमाटर में लेट ब्लाइट रोग (फाइटोफ्थोरा इन्फेस्टेंस) पाया गया।\n"
            "उपचार: कॉपर ऑक्सीक्लोराइड 50% डब्ल्यूपी 3 ग्राम/लीटर पानी में "
            "7-10 दिनों के अंतराल पर छिड़काव करें। संक्रमित पत्तियों और शाखाओं "
            "को हटाकर नष्ट करें। ऊपर से सिंचाई से बचें।"
        ),
        "ta": (
            "தக்காளியில் லேட் ப்ளைட் நோய் கண்டறியப்பட்டது.\n"
            "சிகிச்சை: காப்பர் ஆக்ஸிகுளோரைடு 3 கிராம்/லிட்டர் "
            "7-10 நாட்களுக்கு ஒருமுறை தெளிக்கவும். பாதிக்கப்பட்ட இலைகளை அகற்றவும்."
        ),
        "mr": (
            "टोमॅटोमध्ये उशिरा अंगमारी (लेट ब्लाइट) आढळून आले.\n"
            "उपचार: कॉपर ऑक्सिक्लोराईड 3 ग्राम/लिटर पाण्यात 7-10 दिवसांनी फवारणी करा. "
            "बाधित पाने काढून नष्ट करा. वरून पाणी देणे टाळा."
        ),
    },

    "tomato_early_blight": {
        "en": (
            "Early Blight (Alternaria solani) detected.\n"
            "Treatment: Apply Mancozeb 75% WP at 2.5g/L or Chlorothalonil 75% WP. "
            "Remove lower infected leaves. Mulch soil to prevent splash. "
            "Ensure balanced fertilization (avoid excess nitrogen)."
        ),
        "hi": (
            "टमाटर में अर्ली ब्लाइट रोग पाया गया।\n"
            "उपचार: मैंकोजेब 75% डब्ल्यूपी 2.5 ग्राम/लीटर में छिड़काव करें। "
            "निचली संक्रमित पत्तियां हटाएं। मिट्टी में मल्च डालें।"
        ),
        "ta": ("தக்காளியில் எர்லி ப்ளைட் நோய்.\nமேன்கோஜெப் 2.5 கிராம்/லிட்டர் தெளிக்கவும்."),
        "mr": ("टोमॅटोमध्ये अर्ली ब्लाइट.\nमॅन्कोझेब 2.5 ग्राम/लिटर फवारणी करा."),
    },

    "potato_late_blight": {
        "en": (
            "Potato Late Blight detected.\n"
            "Treatment: Destroy infected plants immediately. Apply Metalaxyl + Mancozeb. "
            "Do not harvest from infected fields for at least 2 weeks. "
            "Plant resistant varieties (Kufri Jyoti, Kufri Giriraj) next season."
        ),
        "hi": (
            "आलू में लेट ब्लाइट पाया गया।\n"
            "उपचार: संक्रमित पौधों को तुरंत नष्ट करें। मेटालेक्सिल + मैंकोजेब का छिड़काव करें। "
            "अगले सीजन में प्रतिरोधी किस्में लगाएं।"
        ),
        "ta": ("உருளைக்கிழங்கில் லேட் ப்ளைட்.\nமெட்டாலக்சில் + மேன்கோஜெப் தெளிக்கவும்."),
        "mr": ("बटाट्यात उशिरा अंगमारी.\nमेटॅलेक्झिल + मॅन्कोझेब फवारणी करा."),
    },

    "healthy": {
        "en": (
            "No disease detected. The plant appears healthy.\n"
            "Recommendation: Continue regular monitoring. Maintain balanced irrigation "
            "and fertilization. Apply preventive fungicide spray if neighboring farms "
            "show disease symptoms."
        ),
        "hi": (
            "कोई रोग नहीं पाया गया। पौधा स्वस्थ दिखता है।\n"
            "सुझाव: नियमित निगरानी जारी रखें। संतुलित सिंचाई बनाए रखें।"
        ),
        "ta": (
            "நோய் கண்டறியப்படவில்லை. செடி ஆரோக்கியமாக உள்ளது.\n"
            "தொடர்ந்து கண்காணிக்கவும்."
        ),
        "mr": (
            "कोणताही रोग आढळला नाही. झाड निरोगी दिसते.\n"
            "नियमित निरीक्षण सुरू ठेवा."
        ),
    },

    "default": {
        "en": (
            "Disease detected: {disease}\n"
            "Confidence: {confidence:.1%}\n"
            "Recommendation: Consult a local agricultural extension officer "
            "or agronomist for precise treatment. Take multiple photos under "
            "good lighting for more accurate diagnosis. "
            "Common preventive measures: remove affected plant parts, improve "
            "drainage, avoid overhead watering, and apply appropriate fungicide."
        ),
        "hi": (
            "रोग पहचाना गया: {disease}\n"
            "विश्वास: {confidence:.1%}\n"
            "सुझाव: स्थानीय कृषि विस्तार अधिकारी से परामर्श लें। "
            "सामान्य उपाय: प्रभावित हिस्से हटाएं, जल निकासी में सुधार करें।"
        ),
        "ta": (
            "நோய் கண்டறியப்பட்டது: {disease}\n"
            "நம்பகத்தன்மை: {confidence:.1%}\n"
            "உள்ளூர் வேளாண் அதிகாரியை அணுகவும்."
        ),
        "mr": (
            "रोग आढळला: {disease}\n"
            "विश्वास: {confidence:.1%}\n"
            "स्थानिक कृषी अधिकाऱ्याचा सल्ला घ्या."
        ),
    },
}


def _disease_to_key(disease_name: str) -> str:
    """
    Convert a disease class name to a template lookup key.

    PlantVillage names: "Tomato___Late_blight" → "tomato_late_blight"
    Dummy names:        "Disease_05" → None (falls back to "default")
    """
    name = disease_name.lower()
    name = name.replace("___", "_").replace(" ", "_").replace("-", "_")
    return name


class AdvisoryGenerator:
    """
    Generates multilingual treatment advisories.

    By default, uses template-based generation (fast, offline).
    To enable neural generation with mT5, pass use_model=True.
    """

    def __init__(self, config: dict, use_model: bool = False):
        self.config = config
        self.use_model = use_model
        self.model = None

        if use_model:
            self._load_mt5_model()

    def _load_mt5_model(self):
        """Load mT5-small for neural advisory generation."""
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            model_name = self.config["model"].get("advisory_model", "google/mt5-small")
            print(f"[Advisory] Loading neural model: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model     = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self.model.eval()
            print("[Advisory] Neural model loaded.")
        except Exception as e:
            print(f"[Advisory] Model load failed ({e}). Falling back to templates.")
            self.use_model = False

    def generate(
        self,
        disease_name: str,
        confidence: float,
        language: str = "en",
    ) -> str:
        """
        Generate advisory text for the diagnosed disease.

        Args:
            disease_name: predicted disease class name
            confidence:   model confidence [0, 1]
            language:     target language code ("en", "hi", "ta", "mr")

        Returns:
            Advisory string in the requested language.
        """
        if self.use_model and self.model is not None:
            return self._neural_generate(disease_name, confidence, language)
        else:
            return self._template_generate(disease_name, confidence, language)

    def _template_generate(
        self,
        disease_name: str,
        confidence: float,
        language: str,
    ) -> str:
        """Fast template-based advisory generation."""
        disease_key = _disease_to_key(disease_name)

        # Check if we have a specific template for this disease
        templates = ADVISORY_TEMPLATES.get(disease_key)

        if templates is None:
            # Check if "healthy" is in the class name
            if "healthy" in disease_name.lower():
                templates = ADVISORY_TEMPLATES["healthy"]
            else:
                # Fall back to generic advisory
                templates = ADVISORY_TEMPLATES["default"]

        # Get language-specific text; fall back to English if not available
        advisory = templates.get(language, templates.get("en", "Advisory not available."))

        # Format template variables
        advisory = advisory.format(
            disease=disease_name,
            confidence=confidence,
        )

        # Add confidence warning if low
        if confidence < 0.5:
            warning = {
                "en": "\n⚠️ Low confidence detection. Please consult an expert.",
                "hi": "\n⚠️ कम विश्वास का पता लगाया गया। कृपया विशेषज्ञ से परामर्श करें।",
                "ta": "\n⚠️ குறைந்த நம்பகத்தன்மை. நிபுணரை அணுகவும்.",
                "mr": "\n⚠️ कमी विश्वास आढळला. तज्ञांचा सल्ला घ्या.",
            }
            advisory += warning.get(language, warning["en"])

        return advisory

    def _neural_generate(
        self,
        disease_name: str,
        confidence: float,
        language: str,
    ) -> str:
        """
        Generate advisory using fine-tuned mT5-small.

        Prompt format: "advisory for {disease} in {language}: "
        The model completes the advisory text.

        Note: For best results, fine-tune mT5 on a disease advisory corpus.
        Out-of-the-box mT5 will produce generic text.
        """
        import torch
        lang_names = {"en": "English", "hi": "Hindi", "ta": "Tamil", "mr": "Marathi"}
        lang_name = lang_names.get(language, "English")

        prompt = f"Generate agricultural advisory in {lang_name} for {disease_name}: "

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=128,
            truncation=True,
        )

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=self.config["model"].get("advisory_max_len", 128),
                num_beams=4,
                early_stopping=True,
            )

        advisory = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return advisory if advisory else self._template_generate(disease_name, confidence, language)
