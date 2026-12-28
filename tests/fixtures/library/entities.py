"""Учебный пример второй области: общие классы, собственные словари."""
from domain.entities import Entity,EntityValue,EntityCode,SlotDescription

E_BOOK_TITLE=Entity(name='BOOK_TITLE',values=[
    EntityValue(value='война и мир',entity_code=EntityCode('VOYNA_I_MIR'),synonyms=['войне и мире','войну и мир']),
    EntityValue(value='мастер и маргарита',entity_code=EntityCode('MASTER_I_MARGARITA'),synonyms=['мастере и маргарите','мастера и маргариту']),
])
E_AUTHOR=Entity(name='AUTHOR',values=[
    EntityValue(value='толстой',entity_code=EntityCode('TOLSTOY'),synonyms=['толстого','толстому','толстым']),
    EntityValue(value='булгаков',entity_code=EntityCode('BULGAKOV'),synonyms=['булгакова','булгакову','булгаковым']),
])
S_BOOK_TITLE=SlotDescription(E_BOOK_TITLE)
S_AUTHOR=SlotDescription(E_AUTHOR)
