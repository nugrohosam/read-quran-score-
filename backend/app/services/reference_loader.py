import json
from pathlib import Path
from typing import List, Optional, Dict, Any
from app.core.config import settings
from app.models.quran import SurahInfo, AyahInfo, LetterInfo


class ReferenceLoader:
    def __init__(self):
        self.data_dir = Path(settings.DATA_DIR)
        self.surahs: Dict[int, SurahInfo] = {}
        self.tajweed_rules: Dict[str, Any] = {}
        self.makhraj_map: Dict[str, Any] = {}
        self._load_data()

    def _load_json(self, filename: str) -> Dict[str, Any]:
        """Load JSON file from data directory."""
        file_path = self.data_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")

        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _load_data(self):
        """Load all reference data files."""
        # Load surah data
        surah_data = self._load_json(settings.SURAH_DATA_FILE)
        for surah in surah_data.get('surahs', []):
            surah_obj = SurahInfo(**surah)
            self.surahs[surah_obj.id] = surah_obj

        # Load tajweed rules
        tajweed_data = self._load_json(settings.TAJWEED_RULES_FILE)
        self.tajweed_rules = tajweed_data.get('rules', {})

        # Load makhraj map
        makhraj_data = self._load_json(settings.MAKHRAJ_MAP_FILE)
        self.makhraj_map = makhraj_data

    def get_surah(self, surah_id: int) -> Optional[SurahInfo]:
        """Get surah information by ID."""
        return self.surahs.get(surah_id)

    def get_ayah(self, surah_id: int, ayah_num: int) -> Optional[AyahInfo]:
        """Get specific ayah information."""
        surah = self.get_surah(surah_id)
        if not surah:
            return None

        for ayah in surah.ayahs:
            if ayah.ayah == ayah_num:
                return ayah

        return None

    def get_tajweed_rule(self, rule_name: str) -> Optional[Dict[str, Any]]:
        """Get tajweed rule details."""
        return self.tajweed_rules.get(rule_name)

    def get_makhraj_for_letter(self, letter: str) -> Optional[str]:
        """Get makhraj category for a given letter."""
        letter_mappings = self.makhraj_map.get('letter_mappings', {})
        return letter_mappings.get(letter)

    def get_makhraj_category(self, category_name: str) -> Optional[Dict[str, Any]]:
        """Get makhraj category details."""
        categories = self.makhraj_map.get('makhraj_categories', {})
        return categories.get(category_name)

    def get_expected_tajweed_for_letter(self, letter_info: LetterInfo) -> List[Dict[str, Any]]:
        """Get expected tajweed rules for a letter."""
        rules = []
        for rule_name in letter_info.tajweed:
            rule = self.get_tajweed_rule(rule_name)
            if rule:
                rules.append({
                    "name": rule_name,
                    "details": rule
                })
        return rules

    def validate_ayah_exists(self, surah_id: int, ayah_num: int) -> bool:
        """Check if ayah exists in reference data."""
        return self.get_ayah(surah_id, ayah_num) is not None


# Global instance
reference_loader = ReferenceLoader()
