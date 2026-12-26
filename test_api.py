"""Run after training with python -m unittest test_api."""
from pathlib import Path
import os
import tempfile
import unittest
from fastapi.testclient import TestClient


class Lookup(unittest.TestCase):
    def test_gallery(self):
        with tempfile.TemporaryDirectory() as temp:
            import app
            old = app.db
            try:
                app.db = str(Path(temp)/'test.sqlite')
                import sqlite3
                with sqlite3.connect(app.db) as con:
                    con.execute('CREATE TABLE photos (id INTEGER PRIMARY KEY,name TEXT,image BLOB,vector BLOB)')
                con.close()
                client = TestClient(app.app)
                image = ('sample.png', Path('samples/amber.png').read_bytes(),'image/png')
                def query():
                    return client.post('/identify',files={'image':image}).json()
                self.assertEqual(query()['status'],'new')
                self.assertEqual(client.post('/identify',files={'image':('bad',b'bad')}).status_code,400)
                def register(name,n):
                    return client.post('/targets',data={'name':name},files=[('images',image)]*n)
                self.assertEqual(register('too many',6).status_code,400)
                self.assertEqual(register('amber',5).status_code,200)
                self.assertEqual(register('amber',1).status_code,409)
                self.assertEqual(query()['match'],'amber')
                for i in range(5):
                    self.assertEqual(register(str(i),1).status_code,200)
                client = TestClient(app.app)
                self.assertEqual(client.get('/health').json()['targets'],6)
                top = query()['closest']
                self.assertEqual(len(top),5)
                self.assertEqual(client.get(top[0]['url']).status_code,200)
                self.assertEqual(client.delete('/targets').status_code,400)
                self.assertEqual(client.get('/health').json()['targets'],6)
                cleared = client.delete('/targets',headers={'X-Confirm-Clear':'CLEAR'})
                self.assertEqual(cleared.json()['removed'],6)
                self.assertEqual(client.get('/health').json()['targets'],0)
                self.assertEqual(client.get(top[0]['url']).status_code,404)
                self.assertEqual(query()['closest'],[])
            finally:
                app.db = old
