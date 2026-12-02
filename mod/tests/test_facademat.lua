-- luajit mod/tests/test_facademat.lua  (photo facades' atlas Materials: facademat.lua; facade-engine, fork addition)
-- A tile's facadeMat makes its Material once (mapTo its name, the atlas as its colorMap, no vertex colours); the same
-- atlas again makes none; a missing file gives a plain wall colour; a restarted server's new folder is taken; a
-- malformed entry is refused.
local dir = (arg[0]:match('^(.*)[/\\]') or '.')
local T = dofile(dir .. '/testlib.lua')
dofile(dir .. '/stubs.lua')
local facademat = require('beamngEarth/facademat')

local exists = { ['/temp/beamngEarth/s/bne_fac_abc.dds'] = true }
FS = { fileExists = function(_, p) return exists[p] == true end }

T.check(facademat.ensure({ name = 'bne_fac_abc', texture = '/temp/beamngEarth/s/bne_fac_abc.dds' }), 'made')
local m = scenetree.findObject('bne_fac_abc')
T.check(m ~= nil and m.fields.mapTo == 'bne_fac_abc', 'the atlas Material, mapped to its name')
T.check(m.fields.colorMap == '/temp/beamngEarth/s/bne_fac_abc.dds', 'the atlas as its colorMap')
T.check(m.fields.vertColor == '0', 'no vertex colours (the photo walls are white in the mesh)')
T.check(facademat.count == 1, 'one Material')

T.check(facademat.ensure({ name = 'bne_fac_abc', texture = '/temp/beamngEarth/s/bne_fac_abc.dds' }), 'again')
T.check(facademat.count == 1, 'the same atlas makes no second Material')

T.check(facademat.ensure({ name = 'bne_fac_gone', texture = '/temp/beamngEarth/s/bne_fac_gone.dds' }), 'missing file')
local g = scenetree.findObject('bne_fac_gone')
T.check(g.fields.colorMap == nil and g.fields.diffuseColor == facademat.FALLBACK_COLOR, 'a plain wall colour')

exists['/temp/beamngEarth/t/bne_fac_abc.dds'] = true
facademat.ensure({ name = 'bne_fac_abc', texture = '/temp/beamngEarth/t/bne_fac_abc.dds' })
T.check(facademat.count == 2, 'still no new Material for a known name')
T.check(m.fields.colorMap == '/temp/beamngEarth/t/bne_fac_abc.dds', 'pointed at the new session\'s file')

T.check(not facademat.ensure(nil), 'nothing for no entry')
T.check(not facademat.ensure({ texture = 'x' }), 'nothing without a name')

T.done('test_facademat')
