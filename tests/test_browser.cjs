const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const script = readFileSync(join(__dirname, '../frontend/static/scripts.js'), 'utf8');

test('only keys saved with explicit consent survive loading', () => {
    const key = 'gpt-newspaper:keys';
    const storage = new Map([['gpt-newspaper:v2', 'preferences']]);
    const checkbox = { checked: false };
    const context = vm.createContext({
        window: { addEventListener() {} },
        document: { getElementById: () => checkbox },
        localStorage: {
            getItem: name => storage.get(name),
            removeItem: name => storage.delete(name),
        },
    });
    vm.runInContext(script, context);

    for (const remember of [undefined, false, 'true']) {
        storage.set(key, JSON.stringify({ tavily: 'legacy', providers: { openai: 'old' }, remember }));
        assert.equal(context.loadKeys().tavily, '');
        assert.equal(storage.has(key), false);
        assert.equal(checkbox.checked, false);
    }
    assert.equal(storage.get('gpt-newspaper:v2'), 'preferences');
    storage.set(key, JSON.stringify({ tavily: 'saved', remember: true }));
    assert.equal(context.loadKeys().tavily, 'saved');
    assert.equal(checkbox.checked, true);
    assert.equal(storage.has(key), true);
});

test('rejection ends the desk progress with its own status', () => {
    const context = vm.createContext({ window: { addEventListener() {} } });
    vm.runInContext(script, context);
    const status = {};
    const classes = new Set();
    const desk = { classList: classes, querySelector: () => status, querySelectorAll: () => [] };
    context.updateDesk(desk, 'rejected', 'The editor declined this draft');
    assert.ok(classes.has('is-rejected'));
    assert.equal(status.textContent, 'The editor declined this draft');
});
