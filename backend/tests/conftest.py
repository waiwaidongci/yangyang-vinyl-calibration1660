import os
import tempfile

import pytest

# Configure an isolated database before any src module reads settings.
_DB_DIR = tempfile.mkdtemp(prefix='vinyl-calibration-tests-')
os.environ.setdefault('DATABASE_URL', f'sqlite:///{_DB_DIR}/test.db')
os.environ.setdefault('SEED_DEMO', 'false')
os.environ.setdefault('JWT_SECRET', 'test-signing-key')


@pytest.fixture()
def db():
    from src.config.database import Base, Session, engine
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with Session() as session:
        yield session


@pytest.fixture()
def accounts(db):
    from src.models.account import Account
    from src.utils.security import hash_password
    actors = {}
    for role in ('analyst', 'admin', 'viewer'):
        account = Account(email=f'{role}@demo.local', role=role, password_hash=hash_password('Demo-2611!'))
        db.add(account)
        actors[role] = account
    db.flush()
    db.commit()
    return actors
