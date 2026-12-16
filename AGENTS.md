## Tests

Use pyfakefs instead of writing to the real filesystem.

Group test cases for the same function in one namespace class. The class only groups those cases: do not subclass `unittest.TestCase`, and do not keep state on it. Name the class `Test` plus the function name in PascalCase. Name each method for the case, without repeating the function name.

```python
class TestFilterDailyNoteNames:
    def test_ignores_non_notes(self, name: str) -> None:
        ...
```
