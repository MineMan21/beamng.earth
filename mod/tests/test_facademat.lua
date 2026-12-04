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

-- a tile with windows: its night glow (dark by day) and its glass's roughness; registered with the night lights
exists['/temp/beamngEarth/s/bne_fac_win.dds'] = true
exists['/temp/beamngEarth/s/bne_fac_win_e.dds'] = true
exists['/temp/beamngEarth/s/bne_fac_win_r.dds'] = true
local nl = require('beamngEarth/nightlights')
facademat.ensure({ name = 'bne_fac_win', texture = '/temp/beamngEarth/s/bne_fac_win.dds',
                   emissive = '/temp/beamngEarth/s/bne_fac_win_e.dds', roughness = '/temp/beamngEarth/s/bne_fac_win_r.dds' })
local w = scenetree.findObject('bne_fac_win')
T.check(w.fields.emissiveMap == '/temp/beamngEarth/s/bne_fac_win_e.dds' and w.fields.emissiveFactor == '0 0 0',
  'the night glow, dark by day')
T.check(w.fields.roughnessMap == '/temp/beamngEarth/s/bne_fac_win_r.dds', 'the glass roughness')
T.check(nl.MATERIALS.bne_fac_win ~= nil, 'registered with the night lights')
T.check(w.fields.baseColorMap == '/temp/beamngEarth/s/bne_fac_win.dds', 'the PBR colour map too')

T.done('test_facademat')
